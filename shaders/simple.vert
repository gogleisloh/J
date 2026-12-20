#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(set = 0, binding = 0) uniform Uniforms {
	mat4 model;
	mat4 view;
	mat4 proj;
	mat4 normalMatrix;
	vec4 cameraPos;
	vec4 lightDir;
	vec4 lightColor;
	vec4 ambient;
	vec4 albedo;
	vec4 specular;
	mat4 lightView;
	mat4 lightProj;
	vec4 shadowParams;
} ubo;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;
layout(location = 3) out vec4 fragShadowCoord;

void main() {
	vec4 worldPos = ubo.model * vec4(in_position, 1.0);
	fragWorldPos = worldPos.xyz;
	fragNormal = mat3(ubo.normalMatrix) * in_normal;
	fragUV = in_uv;
	fragShadowCoord = ubo.lightProj * ubo.lightView * worldPos;
	gl_Position = ubo.proj * ubo.view * worldPos;
}
