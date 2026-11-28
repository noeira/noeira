#version 450
// GLSL twin of gpu_shaders.mojo:AO_BLUR_FRAGMENT_MSL — keep the two in step.

layout(location = 0) in vec2 frag_uv;
layout(location = 0) out vec4 fragColor;

layout(std140, set = 3, binding = 0) uniform AoUniforms {
    vec4 resolution;
    vec4 proj;
    vec4 depth;
    vec4 blur;         // xy one texel along the blur's axis, in uv; z packing distance / 0.05
} u;

layout(set = 2, binding = 0) uniform sampler2D ao_in;

float ao_unpack(vec2 d) {
    return d.x * (256.0 / 257.0) + d.y * (1.0 / 257.0);
}

float ao_noise(vec2 w) {
    return fract(52.9829189 * fract(dot(w, vec2(0.06711056, 0.00583715))));
}

vec3 ao_tap(vec2 uv, vec2 res) {
    ivec2 p = clamp(ivec2(floor(uv * res)), ivec2(0), ivec2(res) - 1);
    return texelFetch(ao_in, p, 0).rgb;
}

void main() {
    vec2 res = u.resolution.xy;
    vec2 uv = gl_FragCoord.xy * u.resolution.zw;
    vec3 data = ao_tap(uv, res);
    if (data.g * data.b == 1.0) {
        fragColor = vec4(data, 1.0);
        return;
    }
    float depth = ao_unpack(data.gb);
    float total = 1.0;
    float sum = data.r;
    vec2 offset = u.blur.xy;
    for (int i = 1; i < 12; i++) {
        float weight = exp(-float(i * i) / 32.0);
        vec3 a = ao_tap(uv + offset, res);
        float da = (ao_unpack(a.gb) - depth) * u.blur.z;
        float wa = weight * max(0.0, 1.0 - da * da);
        sum += a.r * wa;
        total += wa;
        vec3 b = ao_tap(uv - offset, res);
        float db = (ao_unpack(b.gb) - depth) * u.blur.z;
        float wb = weight * max(0.0, 1.0 - db * db);
        sum += b.r * wb;
        total += wb;
        offset += u.blur.xy;
    }
    float ao = sum / total + (ao_noise(gl_FragCoord.xy) - 0.5) / 255.0;
    fragColor = vec4(ao, data.gb, 1.0);
}
