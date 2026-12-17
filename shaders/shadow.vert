#version 450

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

layout(location = 0) in vec3 in_position;

void main() {
	gl_Position = ubo.lightProj * ubo.lightView * ubo.model * vec4(in_position, 1.0);
}
