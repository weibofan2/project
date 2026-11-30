#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "llm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <wchar.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <signal.h>
#endif

#ifdef _WIN32
static wchar_t *utf8_wide(const char *s)
{
    int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (!count) return NULL;
    wchar_t *out = malloc((size_t)count * sizeof *out);
    if (out && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, out, count)) {
        free(out); return NULL;
    }
    return out;
}

/* Windows argv引用规则：反斜杠仅在引号前/末尾加倍，不调用shell。 */
static wchar_t *quote_arg(wchar_t *out, const wchar_t *arg)
{
    *out++ = L'"';
    for (;;) {
        size_t slashes = 0;
        while (*arg == L'\\') { ++slashes; ++arg; }
        if (*arg == L'"' || !*arg) {
            for (size_t i = 0; i < 2 * slashes; ++i) *out++ = L'\\';
            if (!*arg) break;
            *out++ = L'\\'; *out++ = *arg++;
        } else {
            for (size_t i = 0; i < slashes; ++i) *out++ = L'\\';
            *out++ = *arg++;
        }
    }
    *out++ = L'"'; *out = L'\0';
    return out;
}

static int run_python(const char *python, const char *prompt, char *reply, size_t capacity)
{
    SECURITY_ATTRIBUTES security = {sizeof security, NULL, TRUE};
    HANDLE in_read = NULL, in_write = NULL, out_read = NULL, out_write = NULL;
    PROCESS_INFORMATION process = {0};
    wchar_t *program = utf8_wide(python), *command = NULL;
    int result = 1, overflow = 0;
    if (!program || wcslen(program) > 8000) goto cleanup;
    command = calloc(2 * wcslen(program) + 128, sizeof *command);
    if (!command) goto cleanup;
    wchar_t *end = quote_arg(command, program);
    wcscpy(end, L" -u \"llm/python_entry.py\"");
    if (!CreatePipe(&in_read, &in_write, &security, 0) ||
        !CreatePipe(&out_read, &out_write, &security, 0)) goto cleanup;
    if (!SetHandleInformation(in_write, HANDLE_FLAG_INHERIT, 0) ||
        !SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0)) goto cleanup;
    STARTUPINFOW startup = {0};
    startup.cb = sizeof startup;
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = in_read;
    startup.hStdOutput = out_write;
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    if (!CreateProcessW(NULL, command, NULL, NULL, TRUE, CREATE_NO_WINDOW,
                        NULL, NULL, &startup, &process)) {
        fprintf(stderr, "Cannot launch LLM Python (Windows error %lu)\n", GetLastError());
        goto cleanup;
    }
    CloseHandle(in_read); in_read = NULL;
    CloseHandle(out_write); out_write = NULL;
    size_t remaining = strlen(prompt), offset = 0;
    while (remaining) {
        DWORD written = 0, count = remaining > 4096 ? 4096 : (DWORD)remaining;
        if (!WriteFile(in_write, prompt + offset, count, &written, NULL) || !written) goto child_failed;
        offset += written; remaining -= written;
    }
    CloseHandle(in_write); in_write = NULL;
    offset = 0;
    for (;;) {
        char block[1024]; DWORD received = 0;
        if (!ReadFile(out_read, block, sizeof block, &received, NULL)) {
            if (GetLastError() == ERROR_BROKEN_PIPE) break;
            goto child_failed;
        }
        if (!received) break;
        if ((size_t)received > capacity - 1 - offset) overflow = 1;
        if (!overflow) { memcpy(reply + offset, block, received); offset += received; }
    }
    reply[offset] = '\0';
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    if (GetExitCodeProcess(process.hProcess, &exit_code) && exit_code == 0 && !overflow && offset) result = 0;
    goto cleanup;
child_failed:
    TerminateProcess(process.hProcess, 1);
    WaitForSingleObject(process.hProcess, INFINITE);
cleanup:
    if (in_read) CloseHandle(in_read);
    if (in_write) CloseHandle(in_write);
    if (out_read) CloseHandle(out_read);
    if (out_write) CloseHandle(out_write);
    if (process.hThread) CloseHandle(process.hThread);
    if (process.hProcess) CloseHandle(process.hProcess);
    free(command); free(program);
    return result;
}
#else
static int run_python(const char *python, const char *prompt, char *reply, size_t capacity)
{
    int input[2], output[2], status = 0, result = 1, overflow = 0;
    if (pipe(input)) return 1;
    if (pipe(output)) { close(input[0]); close(input[1]); return 1; }
    pid_t child = fork();
    if (child < 0) { close(input[0]); close(input[1]); close(output[0]); close(output[1]); return 1; }
    if (child == 0) {
        if (dup2(input[0], STDIN_FILENO) < 0 || dup2(output[1], STDOUT_FILENO) < 0) _exit(126);
        close(input[0]); close(input[1]); close(output[0]); close(output[1]);
        execlp(python, python, "-u", "llm/python_entry.py", (char *)NULL);
        perror("LLM Python"); _exit(127);
    }
    close(input[0]); close(output[1]);
    struct sigaction ignore, previous;
    memset(&ignore, 0, sizeof ignore); ignore.sa_handler = SIG_IGN;
    sigemptyset(&ignore.sa_mask);
    int signal_set = sigaction(SIGPIPE, &ignore, &previous) == 0;
    size_t remaining = strlen(prompt), offset = 0;
    while (remaining) {
        ssize_t count = write(input[1], prompt + offset, remaining);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        offset += (size_t)count; remaining -= (size_t)count;
    }
    close(input[1]);
    if (signal_set) sigaction(SIGPIPE, &previous, NULL);
    offset = 0;
    for (;;) {
        char block[1024]; ssize_t count = read(output[0], block, sizeof block);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) { if (count < 0) overflow = 1; break; }
        if ((size_t)count > capacity - 1 - offset) overflow = 1;
        if (!overflow) { memcpy(reply + offset, block, (size_t)count); offset += (size_t)count; }
    }
    close(output[0]); reply[offset] = '\0';
    while (waitpid(child, &status, 0) < 0) if (errno != EINTR) return 1;
    if (!remaining && !overflow && offset && WIFEXITED(status) && WEXITSTATUS(status) == 0) result = 0;
    return result;
}
#endif

int llm_generate(const char *prompt, char *reply, size_t capacity)
{
    if (!reply || !capacity) return 1;
    reply[0] = '\0';
    if (!prompt || !*prompt || capacity < 2) return 1;
    const char *python = getenv("LLM_PYTHON");
    if (!python || !*python) python = "python";
    int status = run_python(python, prompt, reply, capacity);
    if (status) reply[0] = '\0';
    return status;
}
