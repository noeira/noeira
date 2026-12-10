#version 450
// GLSL twin of gpu_shaders.mojo:GROUND_VERTEX_MSL — keep the two in step.

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;

layout(location = 0) out vec3 world_pos;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec2 frag_uv;
layout(location = 3) out vec4 obj_material;
layout(location = 4) out vec4 horizon;
layout(location = 5) out vec4 haze;
layout(location = 6) out float cut;

layout(std140, set = 1, binding = 0) uniform SceneUniforms {
    mat4 view_proj;
    vec4 camera_pos;          // xyz eye; w = number of model lights (0..4)
    vec4 light_pos[4];        // xyz world; w = 1 spot, 0 directional
    vec4 light_dir[4];        // xyz unit; w = cos(cutoff), -2 = no cone
    vec4 light_diffuse[4];    // rgb; w = 1 the shadow map's light, 2 casts without a map, 0 does not cast
    vec4 light_specular[4];   // rgb; w = spot exponent
    vec4 light_ambient[4];    // rgb
    vec4 light_atten[4];      // constant, linear, quadratic
    vec4 headlight_ambient;   // rgb; w = active
    vec4 headlight_diffuse;   // rgb; w = global ambient
    vec4 headlight_specular;  // rgb
    vec4 camera_fwd;          // xyz unit view direction
    vec4 ground_params;
    vec4 fog_params;
} scene;

layout(std140, set = 1, binding = 1) uniform ObjectUniforms {
    mat4 model;
    vec4 color;
    vec4 material;    // x=shininess, y=specular, z=has_texture (>0), w=emission
    vec4 tex_params;  // xy = uv repeat, z = 1 for cube mapping
    vec4 tex_scale;   // xyz scales the object-space position for the cube lookup
} obj;

void main() {
    vec4 world = obj.model * vec4(position, 1.0);
    gl_Position = scene.view_proj * world;
    // A hair of depth behind what lies on the plane, per draw — see the MSL twin.
    gl_Position.z += obj.tex_params.z * gl_Position.w;
    world_pos = world.xyz;
    world_normal = vec3(0.0, 0.0, 1.0);
    // A plane's texture coordinates, MuJoCo's — see the MSL twin.
    frag_uv = vec2(world.x * scene.ground_params.x + obj.tex_params.x,
                   obj.tex_params.y - world.y * scene.ground_params.y);
    obj_material = obj.material;
    // The horizon disk and its haze — see the MSL twin.
    horizon = vec4(world.xy - obj.model[3].xy, obj.tex_scale.x, obj.tex_scale.y);
    haze = vec4(obj.color.rgb, obj.tex_scale.z);
    cut = obj.tex_params.w;
}
