#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "process.h"

#define SAMPLE_RATE 16000
#define FRAME_LENGTH 400//25ms
#define FRAME_SHIFT 160//10ms
#define FFT_SIZE 512
#define SPECTRUM_BINS (FFT_SIZE / 2 + 1)
#define MEL_BINS 80
#define LOW_HZ 20.0f
#define HIGH_HZ 8000.0f
#define LOG_FLOOR 1.192092896e-07F
#define PI 3.14159265358979323846264338327950288f

#define VAD_FRAME 160
#define VAD_PRE 3200//最多回取200ms
#define VAD_START 3//连续3帧有声，确认开始
#define VAD_END 50//连续500ms静音，确认结束
#define VAD_MIN_VOICE 10//至少累计10个有声帧

typedef struct
{
    unsigned sample_rate; // 采样率，例如 16000 Hz
    unsigned channels;    // 原始声道数，例如 1 表示单声道
    unsigned bits;        // 原始 PCM 位深，例如 16 bit
    int num_samples; // 采样点总数
    int16_t *samples;    // 采样点
} Wav;
typedef struct{
    int band[2];//对应频带，最多2个
    float weight[2];//对应三角滤波权重
}MelMap;
typedef struct {
    float shift[560];
    float scale[560];
} Cmvn;

static const float default_cmvn_shift[560] = {
    -8.311879f, -8.600912f, -9.615928f, -10.43595f, -11.21292f, -11.88333f, -12.36243f,
    -12.63706f, -12.8818f, -12.83066f, -12.89103f, -12.95666f, -13.19763f, -13.40598f,
    -13.49113f, -13.5546f, -13.55639f, -13.51915f, -13.68284f, -13.53289f, -13.42107f,
    -13.65519f, -13.50713f, -13.75251f, -13.76715f, -13.87408f, -13.73109f, -13.70412f,
    -13.56073f, -13.53488f, -13.54895f, -13.56228f, -13.59408f, -13.62047f, -13.64198f,
    -13.66109f, -13.62669f, -13.58297f, -13.57387f, -13.4739f, -13.53063f, -13.48348f,
    -13.61047f, -13.64716f, -13.71546f, -13.79184f, -13.90614f, -14.03098f, -14.18205f,
    -14.35881f, -14.48419f, -14.60172f, -14.70591f, -14.83362f, -14.92122f, -15.00622f,
    -15.05122f, -15.03119f, -14.99028f, -14.92302f, -14.86927f, -14.82691f, -14.7972f,
    -14.76909f, -14.71356f, -14.61277f, -14.51696f, -14.42252f, -14.36405f, -14.30451f,
    -14.23161f, -14.19851f, -14.16633f, -14.15649f, -14.10504f, -13.99518f, -13.79562f,
    -13.3996f, -12.7767f, -11.71208f, -8.311879f, -8.600912f, -9.615928f, -10.43595f,
    -11.21292f, -11.88333f, -12.36243f, -12.63706f, -12.8818f, -12.83066f, -12.89103f,
    -12.95666f, -13.19763f, -13.40598f, -13.49113f, -13.5546f, -13.55639f, -13.51915f,
    -13.68284f, -13.53289f, -13.42107f, -13.65519f, -13.50713f, -13.75251f, -13.76715f,
    -13.87408f, -13.73109f, -13.70412f, -13.56073f, -13.53488f, -13.54895f, -13.56228f,
    -13.59408f, -13.62047f, -13.64198f, -13.66109f, -13.62669f, -13.58297f, -13.57387f,
    -13.4739f, -13.53063f, -13.48348f, -13.61047f, -13.64716f, -13.71546f, -13.79184f,
    -13.90614f, -14.03098f, -14.18205f, -14.35881f, -14.48419f, -14.60172f, -14.70591f,
    -14.83362f, -14.92122f, -15.00622f, -15.05122f, -15.03119f, -14.99028f, -14.92302f,
    -14.86927f, -14.82691f, -14.7972f, -14.76909f, -14.71356f, -14.61277f, -14.51696f,
    -14.42252f, -14.36405f, -14.30451f, -14.23161f, -14.19851f, -14.16633f, -14.15649f,
    -14.10504f, -13.99518f, -13.79562f, -13.3996f, -12.7767f, -11.71208f, -8.311879f,
    -8.600912f, -9.615928f, -10.43595f, -11.21292f, -11.88333f, -12.36243f, -12.63706f,
    -12.8818f, -12.83066f, -12.89103f, -12.95666f, -13.19763f, -13.40598f, -13.49113f,
    -13.5546f, -13.55639f, -13.51915f, -13.68284f, -13.53289f, -13.42107f, -13.65519f,
    -13.50713f, -13.75251f, -13.76715f, -13.87408f, -13.73109f, -13.70412f, -13.56073f,
    -13.53488f, -13.54895f, -13.56228f, -13.59408f, -13.62047f, -13.64198f, -13.66109f,
    -13.62669f, -13.58297f, -13.57387f, -13.4739f, -13.53063f, -13.48348f, -13.61047f,
    -13.64716f, -13.71546f, -13.79184f, -13.90614f, -14.03098f, -14.18205f, -14.35881f,
    -14.48419f, -14.60172f, -14.70591f, -14.83362f, -14.92122f, -15.00622f, -15.05122f,
    -15.03119f, -14.99028f, -14.92302f, -14.86927f, -14.82691f, -14.7972f, -14.76909f,
    -14.71356f, -14.61277f, -14.51696f, -14.42252f, -14.36405f, -14.30451f, -14.23161f,
    -14.19851f, -14.16633f, -14.15649f, -14.10504f, -13.99518f, -13.79562f, -13.3996f,
    -12.7767f, -11.71208f, -8.311879f, -8.600912f, -9.615928f, -10.43595f, -11.21292f,
    -11.88333f, -12.36243f, -12.63706f, -12.8818f, -12.83066f, -12.89103f, -12.95666f,
    -13.19763f, -13.40598f, -13.49113f, -13.5546f, -13.55639f, -13.51915f, -13.68284f,
    -13.53289f, -13.42107f, -13.65519f, -13.50713f, -13.75251f, -13.76715f, -13.87408f,
    -13.73109f, -13.70412f, -13.56073f, -13.53488f, -13.54895f, -13.56228f, -13.59408f,
    -13.62047f, -13.64198f, -13.66109f, -13.62669f, -13.58297f, -13.57387f, -13.4739f,
    -13.53063f, -13.48348f, -13.61047f, -13.64716f, -13.71546f, -13.79184f, -13.90614f,
    -14.03098f, -14.18205f, -14.35881f, -14.48419f, -14.60172f, -14.70591f, -14.83362f,
    -14.92122f, -15.00622f, -15.05122f, -15.03119f, -14.99028f, -14.92302f, -14.86927f,
    -14.82691f, -14.7972f, -14.76909f, -14.71356f, -14.61277f, -14.51696f, -14.42252f,
    -14.36405f, -14.30451f, -14.23161f, -14.19851f, -14.16633f, -14.15649f, -14.10504f,
    -13.99518f, -13.79562f, -13.3996f, -12.7767f, -11.71208f, -8.311879f, -8.600912f,
    -9.615928f, -10.43595f, -11.21292f, -11.88333f, -12.36243f, -12.63706f, -12.8818f,
    -12.83066f, -12.89103f, -12.95666f, -13.19763f, -13.40598f, -13.49113f, -13.5546f,
    -13.55639f, -13.51915f, -13.68284f, -13.53289f, -13.42107f, -13.65519f, -13.50713f,
    -13.75251f, -13.76715f, -13.87408f, -13.73109f, -13.70412f, -13.56073f, -13.53488f,
    -13.54895f, -13.56228f, -13.59408f, -13.62047f, -13.64198f, -13.66109f, -13.62669f,
    -13.58297f, -13.57387f, -13.4739f, -13.53063f, -13.48348f, -13.61047f, -13.64716f,
    -13.71546f, -13.79184f, -13.90614f, -14.03098f, -14.18205f, -14.35881f, -14.48419f,
    -14.60172f, -14.70591f, -14.83362f, -14.92122f, -15.00622f, -15.05122f, -15.03119f,
    -14.99028f, -14.92302f, -14.86927f, -14.82691f, -14.7972f, -14.76909f, -14.71356f,
    -14.61277f, -14.51696f, -14.42252f, -14.36405f, -14.30451f, -14.23161f, -14.19851f,
    -14.16633f, -14.15649f, -14.10504f, -13.99518f, -13.79562f, -13.3996f, -12.7767f,
    -11.71208f, -8.311879f, -8.600912f, -9.615928f, -10.43595f, -11.21292f, -11.88333f,
    -12.36243f, -12.63706f, -12.8818f, -12.83066f, -12.89103f, -12.95666f, -13.19763f,
    -13.40598f, -13.49113f, -13.5546f, -13.55639f, -13.51915f, -13.68284f, -13.53289f,
    -13.42107f, -13.65519f, -13.50713f, -13.75251f, -13.76715f, -13.87408f, -13.73109f,
    -13.70412f, -13.56073f, -13.53488f, -13.54895f, -13.56228f, -13.59408f, -13.62047f,
    -13.64198f, -13.66109f, -13.62669f, -13.58297f, -13.57387f, -13.4739f, -13.53063f,
    -13.48348f, -13.61047f, -13.64716f, -13.71546f, -13.79184f, -13.90614f, -14.03098f,
    -14.18205f, -14.35881f, -14.48419f, -14.60172f, -14.70591f, -14.83362f, -14.92122f,
    -15.00622f, -15.05122f, -15.03119f, -14.99028f, -14.92302f, -14.86927f, -14.82691f,
    -14.7972f, -14.76909f, -14.71356f, -14.61277f, -14.51696f, -14.42252f, -14.36405f,
    -14.30451f, -14.23161f, -14.19851f, -14.16633f, -14.15649f, -14.10504f, -13.99518f,
    -13.79562f, -13.3996f, -12.7767f, -11.71208f, -8.311879f, -8.600912f, -9.615928f,
    -10.43595f, -11.21292f, -11.88333f, -12.36243f, -12.63706f, -12.8818f, -12.83066f,
    -12.89103f, -12.95666f, -13.19763f, -13.40598f, -13.49113f, -13.5546f, -13.55639f,
    -13.51915f, -13.68284f, -13.53289f, -13.42107f, -13.65519f, -13.50713f, -13.75251f,
    -13.76715f, -13.87408f, -13.73109f, -13.70412f, -13.56073f, -13.53488f, -13.54895f,
    -13.56228f, -13.59408f, -13.62047f, -13.64198f, -13.66109f, -13.62669f, -13.58297f,
    -13.57387f, -13.4739f, -13.53063f, -13.48348f, -13.61047f, -13.64716f, -13.71546f,
    -13.79184f, -13.90614f, -14.03098f, -14.18205f, -14.35881f, -14.48419f, -14.60172f,
    -14.70591f, -14.83362f, -14.92122f, -15.00622f, -15.05122f, -15.03119f, -14.99028f,
    -14.92302f, -14.86927f, -14.82691f, -14.7972f, -14.76909f, -14.71356f, -14.61277f,
    -14.51696f, -14.42252f, -14.36405f, -14.30451f, -14.23161f, -14.19851f, -14.16633f,
    -14.15649f, -14.10504f, -13.99518f, -13.79562f, -13.3996f, -12.7767f, -11.71208f,
};

static const float default_cmvn_scale[560] = {
    0.155775f, 0.154484f, 0.1527379f, 0.1518718f, 0.1506028f, 0.1489256f, 0.147067f,
    0.1447061f, 0.1436307f, 0.1443568f, 0.1451849f, 0.1455157f, 0.1452821f, 0.1445717f,
    0.1439195f, 0.1435867f, 0.1436018f, 0.1438781f, 0.1442086f, 0.1448844f, 0.1454756f,
    0.145663f, 0.146268f, 0.1467386f, 0.1472724f, 0.147664f, 0.1480913f, 0.1483739f,
    0.1488841f, 0.1493636f, 0.1497088f, 0.1500379f, 0.1502916f, 0.1505389f, 0.1506787f,
    0.1507102f, 0.1505992f, 0.1505445f, 0.1505938f, 0.1508133f, 0.1509569f, 0.1512396f,
    0.1514625f, 0.1516195f, 0.1516156f, 0.1515561f, 0.1514966f, 0.1513976f, 0.1512612f,
    0.151076f, 0.1510596f, 0.1510431f, 0.151077f, 0.1511168f, 0.1511917f, 0.151023f,
    0.1508045f, 0.1505885f, 0.1503493f, 0.1502373f, 0.1501726f, 0.1500762f, 0.1500065f,
    0.1499782f, 0.150057f, 0.1502658f, 0.150469f, 0.1505335f, 0.1505505f, 0.1505328f,
    0.1504275f, 0.1502438f, 0.1499674f, 0.1497118f, 0.1494661f, 0.1493102f, 0.1493681f,
    0.1495501f, 0.1499738f, 0.1509654f, 0.155775f, 0.154484f, 0.1527379f, 0.1518718f,
    0.1506028f, 0.1489256f, 0.147067f, 0.1447061f, 0.1436307f, 0.1443568f, 0.1451849f,
    0.1455157f, 0.1452821f, 0.1445717f, 0.1439195f, 0.1435867f, 0.1436018f, 0.1438781f,
    0.1442086f, 0.1448844f, 0.1454756f, 0.145663f, 0.146268f, 0.1467386f, 0.1472724f,
    0.147664f, 0.1480913f, 0.1483739f, 0.1488841f, 0.1493636f, 0.1497088f, 0.1500379f,
    0.1502916f, 0.1505389f, 0.1506787f, 0.1507102f, 0.1505992f, 0.1505445f, 0.1505938f,
    0.1508133f, 0.1509569f, 0.1512396f, 0.1514625f, 0.1516195f, 0.1516156f, 0.1515561f,
    0.1514966f, 0.1513976f, 0.1512612f, 0.151076f, 0.1510596f, 0.1510431f, 0.151077f,
    0.1511168f, 0.1511917f, 0.151023f, 0.1508045f, 0.1505885f, 0.1503493f, 0.1502373f,
    0.1501726f, 0.1500762f, 0.1500065f, 0.1499782f, 0.150057f, 0.1502658f, 0.150469f,
    0.1505335f, 0.1505505f, 0.1505328f, 0.1504275f, 0.1502438f, 0.1499674f, 0.1497118f,
    0.1494661f, 0.1493102f, 0.1493681f, 0.1495501f, 0.1499738f, 0.1509654f, 0.155775f,
    0.154484f, 0.1527379f, 0.1518718f, 0.1506028f, 0.1489256f, 0.147067f, 0.1447061f,
    0.1436307f, 0.1443568f, 0.1451849f, 0.1455157f, 0.1452821f, 0.1445717f, 0.1439195f,
    0.1435867f, 0.1436018f, 0.1438781f, 0.1442086f, 0.1448844f, 0.1454756f, 0.145663f,
    0.146268f, 0.1467386f, 0.1472724f, 0.147664f, 0.1480913f, 0.1483739f, 0.1488841f,
    0.1493636f, 0.1497088f, 0.1500379f, 0.1502916f, 0.1505389f, 0.1506787f, 0.1507102f,
    0.1505992f, 0.1505445f, 0.1505938f, 0.1508133f, 0.1509569f, 0.1512396f, 0.1514625f,
    0.1516195f, 0.1516156f, 0.1515561f, 0.1514966f, 0.1513976f, 0.1512612f, 0.151076f,
    0.1510596f, 0.1510431f, 0.151077f, 0.1511168f, 0.1511917f, 0.151023f, 0.1508045f,
    0.1505885f, 0.1503493f, 0.1502373f, 0.1501726f, 0.1500762f, 0.1500065f, 0.1499782f,
    0.150057f, 0.1502658f, 0.150469f, 0.1505335f, 0.1505505f, 0.1505328f, 0.1504275f,
    0.1502438f, 0.1499674f, 0.1497118f, 0.1494661f, 0.1493102f, 0.1493681f, 0.1495501f,
    0.1499738f, 0.1509654f, 0.155775f, 0.154484f, 0.1527379f, 0.1518718f, 0.1506028f,
    0.1489256f, 0.147067f, 0.1447061f, 0.1436307f, 0.1443568f, 0.1451849f, 0.1455157f,
    0.1452821f, 0.1445717f, 0.1439195f, 0.1435867f, 0.1436018f, 0.1438781f, 0.1442086f,
    0.1448844f, 0.1454756f, 0.145663f, 0.146268f, 0.1467386f, 0.1472724f, 0.147664f,
    0.1480913f, 0.1483739f, 0.1488841f, 0.1493636f, 0.1497088f, 0.1500379f, 0.1502916f,
    0.1505389f, 0.1506787f, 0.1507102f, 0.1505992f, 0.1505445f, 0.1505938f, 0.1508133f,
    0.1509569f, 0.1512396f, 0.1514625f, 0.1516195f, 0.1516156f, 0.1515561f, 0.1514966f,
    0.1513976f, 0.1512612f, 0.151076f, 0.1510596f, 0.1510431f, 0.151077f, 0.1511168f,
    0.1511917f, 0.151023f, 0.1508045f, 0.1505885f, 0.1503493f, 0.1502373f, 0.1501726f,
    0.1500762f, 0.1500065f, 0.1499782f, 0.150057f, 0.1502658f, 0.150469f, 0.1505335f,
    0.1505505f, 0.1505328f, 0.1504275f, 0.1502438f, 0.1499674f, 0.1497118f, 0.1494661f,
    0.1493102f, 0.1493681f, 0.1495501f, 0.1499738f, 0.1509654f, 0.155775f, 0.154484f,
    0.1527379f, 0.1518718f, 0.1506028f, 0.1489256f, 0.147067f, 0.1447061f, 0.1436307f,
    0.1443568f, 0.1451849f, 0.1455157f, 0.1452821f, 0.1445717f, 0.1439195f, 0.1435867f,
    0.1436018f, 0.1438781f, 0.1442086f, 0.1448844f, 0.1454756f, 0.145663f, 0.146268f,
    0.1467386f, 0.1472724f, 0.147664f, 0.1480913f, 0.1483739f, 0.1488841f, 0.1493636f,
    0.1497088f, 0.1500379f, 0.1502916f, 0.1505389f, 0.1506787f, 0.1507102f, 0.1505992f,
    0.1505445f, 0.1505938f, 0.1508133f, 0.1509569f, 0.1512396f, 0.1514625f, 0.1516195f,
    0.1516156f, 0.1515561f, 0.1514966f, 0.1513976f, 0.1512612f, 0.151076f, 0.1510596f,
    0.1510431f, 0.151077f, 0.1511168f, 0.1511917f, 0.151023f, 0.1508045f, 0.1505885f,
    0.1503493f, 0.1502373f, 0.1501726f, 0.1500762f, 0.1500065f, 0.1499782f, 0.150057f,
    0.1502658f, 0.150469f, 0.1505335f, 0.1505505f, 0.1505328f, 0.1504275f, 0.1502438f,
    0.1499674f, 0.1497118f, 0.1494661f, 0.1493102f, 0.1493681f, 0.1495501f, 0.1499738f,
    0.1509654f, 0.155775f, 0.154484f, 0.1527379f, 0.1518718f, 0.1506028f, 0.1489256f,
    0.147067f, 0.1447061f, 0.1436307f, 0.1443568f, 0.1451849f, 0.1455157f, 0.1452821f,
    0.1445717f, 0.1439195f, 0.1435867f, 0.1436018f, 0.1438781f, 0.1442086f, 0.1448844f,
    0.1454756f, 0.145663f, 0.146268f, 0.1467386f, 0.1472724f, 0.147664f, 0.1480913f,
    0.1483739f, 0.1488841f, 0.1493636f, 0.1497088f, 0.1500379f, 0.1502916f, 0.1505389f,
    0.1506787f, 0.1507102f, 0.1505992f, 0.1505445f, 0.1505938f, 0.1508133f, 0.1509569f,
    0.1512396f, 0.1514625f, 0.1516195f, 0.1516156f, 0.1515561f, 0.1514966f, 0.1513976f,
    0.1512612f, 0.151076f, 0.1510596f, 0.1510431f, 0.151077f, 0.1511168f, 0.1511917f,
    0.151023f, 0.1508045f, 0.1505885f, 0.1503493f, 0.1502373f, 0.1501726f, 0.1500762f,
    0.1500065f, 0.1499782f, 0.150057f, 0.1502658f, 0.150469f, 0.1505335f, 0.1505505f,
    0.1505328f, 0.1504275f, 0.1502438f, 0.1499674f, 0.1497118f, 0.1494661f, 0.1493102f,
    0.1493681f, 0.1495501f, 0.1499738f, 0.1509654f, 0.155775f, 0.154484f, 0.1527379f,
    0.1518718f, 0.1506028f, 0.1489256f, 0.147067f, 0.1447061f, 0.1436307f, 0.1443568f,
    0.1451849f, 0.1455157f, 0.1452821f, 0.1445717f, 0.1439195f, 0.1435867f, 0.1436018f,
    0.1438781f, 0.1442086f, 0.1448844f, 0.1454756f, 0.145663f, 0.146268f, 0.1467386f,
    0.1472724f, 0.147664f, 0.1480913f, 0.1483739f, 0.1488841f, 0.1493636f, 0.1497088f,
    0.1500379f, 0.1502916f, 0.1505389f, 0.1506787f, 0.1507102f, 0.1505992f, 0.1505445f,
    0.1505938f, 0.1508133f, 0.1509569f, 0.1512396f, 0.1514625f, 0.1516195f, 0.1516156f,
    0.1515561f, 0.1514966f, 0.1513976f, 0.1512612f, 0.151076f, 0.1510596f, 0.1510431f,
    0.151077f, 0.1511168f, 0.1511917f, 0.151023f, 0.1508045f, 0.1505885f, 0.1503493f,
    0.1502373f, 0.1501726f, 0.1500762f, 0.1500065f, 0.1499782f, 0.150057f, 0.1502658f,
    0.150469f, 0.1505335f, 0.1505505f, 0.1505328f, 0.1504275f, 0.1502438f, 0.1499674f,
    0.1497118f, 0.1494661f, 0.1493102f, 0.1493681f, 0.1495501f, 0.1499738f, 0.1509654f,
};

Wav wav = {0};
MelMap mel_map[SPECTRUM_BINS] = {0};
Cmvn cmvn = {0};
// WAV 字段按小端保存
uint16_t le16(const unsigned char *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

uint32_t le32(const unsigned char *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int process_wav(const char *filename)
{
    free(wav.samples);
    wav = (Wav){0};
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        perror(filename);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0)
        goto invalid;
    long file_size = ftell(fp);
    if (file_size < 12 || fseek(fp, 0, SEEK_SET) != 0)
        goto invalid;
    unsigned char header[12];
    if (fread(header, 1, sizeof header, fp) != sizeof header ||
        memcmp(header, "RIFF", 4) != 0 || memcmp(header + 8, "WAVE", 4) != 0)
        goto invalid;
    uint64_t riff_end = UINT64_C(8) + le32(header + 4); // 末尾
    if (riff_end < 12 || riff_end > (uint64_t)file_size)
        goto invalid;
    uint64_t position = 12;
    int format = 0;
    uint32_t block_align = 0;
    uint64_t data_offset = 0;
    uint64_t data_size = 0;
    while (position < riff_end)
    { // 跳过LIST块
        if (riff_end - position < 8 || fseek(fp, (long)position, SEEK_SET) != 0)
            goto invalid;
        unsigned char chunk[8];
        if (fread(chunk, 1, sizeof chunk, fp) != sizeof chunk)
            goto invalid;
        uint32_t size = le32(chunk + 4);              // chunk的大小
        uint64_t payload = position + 8;              // 移到chunk的数据处
        uint64_t next = payload + size + (size & 1u); // 下一个chunk位置
        if (next > riff_end)
            goto invalid;
        if (memcmp(chunk, "fmt ", 4) == 0)
        {
            unsigned char fmt[16];
            if (size < sizeof fmt || fread(fmt, 1, sizeof fmt, fp) != sizeof fmt)
                goto invalid;
            format = le16(fmt);
            wav.channels = le16(fmt + 2);    // 声道数
            wav.sample_rate = le32(fmt + 4); // 采样率
            block_align = le16(fmt + 12);    // 每个采样点的字节数 2
            wav.bits = le16(fmt + 14);       // 位深
        }
        else if (memcmp(chunk, "data ", 4) == 0)
        {
            data_offset = payload; // pcm数据
            data_size = size;
        }
        position = next;
    }
    if (format != 1 || wav.channels != 1 || wav.sample_rate != SAMPLE_RATE ||
        wav.bits != 16 || block_align != 2 || data_size % 2 != 0 ||
        data_size / 2 < FRAME_LENGTH || data_size / 2 > INT_MAX || !data_offset)
        goto invalid;
    wav.num_samples = (int)(data_size / 2);
    wav.samples = malloc(wav.num_samples * sizeof *wav.samples);
    if (!wav.samples || fseek(fp, (long)data_offset, SEEK_SET) != 0)
        goto invalid;
    for (int i = 0; i < wav.num_samples; ++i)
    {
        unsigned char sample[2]; // 读入字节再转 不依赖大小端
        if (fread(sample, 1, sizeof sample, fp) != sizeof sample)
            goto invalid;
        uint16_t value = le16(sample); // 小端方式读取
        int16_t signed_value;          // 无符号转有符号
        if (value < 0x8000u)
        {
            signed_value = (int16_t)value;
        }
        else
        {
            signed_value = (int16_t)((int32_t)value - 65536);
        }
        wav.samples[i] = signed_value; // 整数 PCM
    }
    if (fclose(fp) == 0)
        return 0;
    fprintf(stderr, "Failed to close WAV: %s\n", filename);
    free(wav.samples);
    wav = (Wav){0};
    return 1;

invalid:
    fprintf(stderr, "Invalid WAV (requires 16 kHz mono 16-bit PCM, >=25 ms): %s\n", filename);
    fclose(fp);
    free(wav.samples);
    wav = (Wav){0};
    return 1;
}
//VAD
float vad_energy(int16_t *samples, int count)
{
    float sum = 0.0f, square = 0.0f;
    for (int i = 0; i < count; ++i)
    {
        float x = samples[i];
        sum += x;
        square += x * x;
    }
    float mean = sum / count;
    float energy = square / count - mean * mean;
    return energy > 0.0f ? energy : 0.0f;
}
//切段
void vad_segment(Wav *wav, int begin, int end, int voice, int *segments){
    if (end - begin < FRAME_LENGTH || (voice < VAD_MIN_VOICE)) return;
    Wav part = *wav;
    part.num_samples = end - begin;
    part.samples = wav->samples + begin;
    int index = ++*segments;
    printf("VAD segment %d: start=%.3fs, length=%.3fs, samples=%d\n",
           index, (float)begin / SAMPLE_RATE,
           (float)part.num_samples / SAMPLE_RATE, part.num_samples);
    //Fbank raw = extract_fbank(&part);
    //Fbank res = lfr_cmvn(&raw);
    ///free(res.data);
    //free(raw.data);
}
int vad(Wav *wav,float threshold)
{
    int active = 0;//状态:等待说话/正在说话
    int onset = 0;//连续有声帧数，达到3确认开始
    int quiet = 0;//静音帧数
    int voice = 0;//说话期间累计的有声帧数
    int begin = 0, segments = 0;
    float stop_threshold = threshold * 0.5f;

    for(int pos = 0;pos < wav->num_samples;){
        int count = wav->num_samples - pos;
        if(count > VAD_FRAME) count = VAD_FRAME;
        int end = pos + count;
        float energy = vad_energy(wav->samples + pos,count);
        if(!active){//等待说话状态
            onset = energy >= threshold ? onset+1 : 0;
            if(onset >= VAD_START){
                active = 1;//切换状态
                begin = end > VAD_PRE ? end - VAD_PRE : 0;//只提取说话前200ms
                voice = onset;
                quiet = 0;
            }
        }else{//说话状态
            if (energy >= stop_threshold){
                quiet = 0;//静音帧数
                ++voice;
            }else ++quiet;
            if(quiet >= VAD_END){//500ms静音
                //提取语音段
                vad_segment(wav,begin,end,voice,&segments);
                active = onset = quiet = voice = 0;
            }
        }
        pos = end;
    }
    return segments;
}
void dft(float x[FFT_SIZE], float re[FFT_SIZE], float im[FFT_SIZE])
{
    for (int k = 0; k < FFT_SIZE; ++k)
    {
        re[k] = 0.0f;
        im[k] = 0.0f;
        for (int n = 0; n < FFT_SIZE; ++n)
        {
            float angle = 2.0f * PI * k * n / FFT_SIZE;
            re[k] += x[n] * cosf(angle);
            im[k] -= x[n] * sinf(angle);
        }
    }
}

void fft(float re[FFT_SIZE], float im[FFT_SIZE])
{
    //保存每一级的中间结果，初始是时域值  cos sin
    float tmp_re[FFT_SIZE];
    float tmp_im[FFT_SIZE];
    //从2开始，逐级合并到FFT_SIZE
    for (int length = 2; length <= FFT_SIZE; length *= 2)
    {
        int half = length / 2;//上一级小dft长度
        int group_count = FFT_SIZE / length;//这一级的组数
        for (int group = 0; group < group_count; ++group)
        {
            //上一级两个小dft的起始位置
            int even_start = group * half;//偶数组起始位置
            int odd_start = (group + group_count) * half;//奇数组起始位置
            int out_start = group * length;//合并结果的存放位置
            for (int k = 0; k < half; ++k)
            {
                float er = re[even_start + k];//E[k] 偶数组小dft
                float ei = im[even_start + k];
                float odd_r = re[odd_start + k];//O[k] 奇数组小dft
                float odd_i = im[odd_start + k];
                float angle = -2.0f * PI * k / length;// W_length^k旋转因子
                float wr = cosf(angle);
                float wi = sinf(angle);
                //t = W_length^k * O[k] 
                float tr = wr * odd_r - wi * odd_i;
                float ti = wr * odd_i + wi * odd_r;
                //X[k] = E[k] + t 前半
                tmp_re[out_start + k] = er + tr;
                tmp_im[out_start + k] = ei + ti;
                //X[k + half] = E[k] - t 后半
                tmp_re[out_start + half + k] = er - tr;
                tmp_im[out_start + half + k] = ei - ti;
            }
        }
        for (int i = 0; i < FFT_SIZE; ++i)
        {
            re[i] = tmp_re[i];
            im[i] = tmp_im[i];
        }
    }
}
//加窗
void hamming(float window[FRAME_LENGTH])
{
    for (int n = 0; n < FRAME_LENGTH; ++n)
        window[n] = 0.54f - 0.46f * cosf(2.0f * PI * n / (FRAME_LENGTH - 1));
}
//转mel坐标
float hz_to_mel(float hz)
{
    return 1127.0f * logf(1.0f + hz / 700.0f);
}
void make_mel(void)
{
    float mel_low = hz_to_mel(LOW_HZ);
    float mel_high = hz_to_mel(HIGH_HZ);
    float mel_step = (mel_high - mel_low) / (MEL_BINS + 1);
    float points[MEL_BINS + 2];
    for (int i = 0; i < MEL_BINS + 2; ++i)
    {
        points[i] = mel_low + i * mel_step;
    }
    int it = 0;
    for (int k = 0;k < SPECTRUM_BINS;++k)
    {
        mel_map[k] = (MelMap){{-1, -1}, {0.0f, 0.0f}};
        float mel = hz_to_mel((float)k * SAMPLE_RATE / FFT_SIZE);
        if (mel <= points[0] || mel >= points[MEL_BINS + 1]) continue;
        while(it < MEL_BINS + 1 && mel > points[it + 1]) ++it;
        float left = points[it];//三角滤波器交集
        float right = points[it + 1];
        int j = 0;
        //第一个滤波器下降边
        if(it>0 && mel < right){
            mel_map[k].band[j] = it - 1;
            mel_map[k].weight[j] = (right - mel) / (right - left);
            ++j;
        }
        //第二个滤波器上升边
        if(it < MEL_BINS){
            mel_map[k].band[j] = it;
            mel_map[k].weight[j] = (mel - left) / (right - left);
        }
    }
}
// 分帧处理->加窗->FFT->滤波器->对数变换
Fbank extract_fbank(Wav *wav)
{
    Fbank result = {0};
    if (!wav || !wav->samples || wav->num_samples < FRAME_LENGTH)
        return result;
    result.rows = (wav->num_samples - FRAME_LENGTH) / FRAME_SHIFT + 1;//总帧数
    result.cols = MEL_BINS;
    result.data = malloc(result.rows * result.cols * sizeof *result.data);//T，80
    if (!result.data)
        return (Fbank){0};
    float window[FRAME_LENGTH];
    hamming(window);//加窗
    //make_mel();//mel滤波器生成
    for(int t = 0;t < result.rows;++t){
        float frame[FRAME_LENGTH];
        float padded[FFT_SIZE] = {0.0f};
        float re[FFT_SIZE] = {0.0f};
        float im[FFT_SIZE] = {0.0f};
        float power[SPECTRUM_BINS];//功率谱
        float energy[MEL_BINS] = {0.0f};//mel能量谱
        int start = t * FRAME_SHIFT;
        for(int n = 0;n < FRAME_LENGTH;++n){
            frame[n] = wav->samples[start + n];
        }
        //去均值
        float sum = 0.0f;
        for (int n = 0; n < FRAME_LENGTH; ++n) sum += frame[n];
        float mean = sum / FRAME_LENGTH;
        for (int n = 0; n < FRAME_LENGTH; ++n) frame[n] -= mean;
        //-0.97前一个，突出高频
        for (int n = FRAME_LENGTH - 1; n > 0; --n)
            frame[n] -= 0.97f * frame[n - 1];
        frame[0] -= 0.97f * frame[0];
        //加窗
        for(int n = 0;n < FRAME_LENGTH;++n)
            padded[n] = frame[n] * window[n]; 
        //dft(padded,re, im);//DFT
        memcpy(re, padded, FRAME_LENGTH * sizeof *re);
        fft(re, im);//FFT
        for(int k = 0;k < SPECTRUM_BINS;++k)
            power[k] = re[k] * re[k] + im[k] * im[k];
        //频谱能量累积
        for(int k = 0;k < SPECTRUM_BINS;++k){
            for(int j = 0;j < 2;++j){
                int band = mel_map[k].band[j];
                if(band >= 0){
                    energy[band] += mel_map[k].weight[j] * power[k];//滤波
                }
            }
        }
        //对数变换
        float *row = result.data + t * result.cols;
        for(int j = 0;j < MEL_BINS;++j){
            row[j] = logf(fmaxf(energy[j] , LOG_FLOOR));
        }
    }
    return result;
}
void load_cmvn(void)
{
    memcpy(cmvn.shift, default_cmvn_shift, sizeof default_cmvn_shift);
    memcpy(cmvn.scale, default_cmvn_scale, sizeof default_cmvn_scale);
}
//每次取7帧，前移6帧
Fbank lfr_cmvn(Fbank *raw){
    Fbank result = {0};
    if (!raw || !raw->data || raw->rows <= 0 || raw->cols != MEL_BINS)
        return result;
    result.rows = raw->rows / 6 + (raw->rows % 6 != 0 ? 1 : 0);
    result.cols = 560;
    result.data = malloc(result.rows * result.cols * sizeof *result.data);
    if (!result.data)
        return (Fbank){0};
    for(int i = 0;i < result.rows;++i){
        float *row = result.data + i * result.cols;
        for(int j = 0;j < 7;++j){
            int source = i * 6 + j - 3;
            if(source < 0) source = 0;
            if(source >= raw->rows) source = raw->rows - 1;
            memcpy(row + j * MEL_BINS, raw->data + source * raw->cols, raw->cols * sizeof *raw->data);
        }
        for(int d=0;d < result.cols;++d){
            row[d] += cmvn.shift[d];
            row[d] *= cmvn.scale[d];
        }
    }
    return result;
}

void free_fbank(Fbank *fbank)
{
    if (fbank) {
        free(fbank->data);
        *fbank = (Fbank){0};
    }
}

int preprocess_wav(const char *path, Fbank *res)
{
    if (!path || !res)
        return 1;
    *res = (Fbank){0};
    load_cmvn();
    make_mel();
    if (process_wav(path))
        return 1;
    Fbank raw = extract_fbank(&wav);
    *res = lfr_cmvn(&raw);
    free_fbank(&raw);
    free(wav.samples);
    wav = (Wav){0};
    if (!res->data) {
        fputs("Failed to allocate audio features\n", stderr);
        return 1;
    }
    return 0;
}

#ifndef ASR_PROCESS_NO_MAIN
int main(void)
{
    Fbank res = {0};
    if (preprocess_wav("test4.wav", &res))
        return 1;
    printf("features: float32[%d,%d] in memory\n", res.rows, res.cols);
    free_fbank(&res);
    return 0;
}
#endif
