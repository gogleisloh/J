#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;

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
} ubo;

layout(set = 0, binding = 1) uniform sampler2D texSampler;

layout(location = 0) out vec4 out_frag_color;

void main() {
	vec3 N = normalize(fragNormal);
	vec3 L = normalize(ubo.lightDir.xyz);
	vec3 V = normalize(ubo.cameraPos.xyz - fragWorldPos);
	vec3 H = normalize(L + V);

	vec3 albedo = texture(texSampler, fragUV).rgb;

	vec3 ambient = ubo.ambient.rgb * albedo;

	float diff = max(dot(N, L), 0.0);
	vec3 diffuse = diff * ubo.lightColor.rgb * ubo.lightColor.w * albedo;

	float spec = 0.0;
	if (diff > 0.0) {
		spec = pow(max(dot(N, H), 0.0), max(ubo.specular.w, 1.0));
	}
	vec3 specular = spec * ubo.lightColor.rgb * ubo.lightColor.w * ubo.specular.rgb;

	vec3 color = ambient + diffuse + specular;
	out_frag_color = vec4(clamp(color, 0.0, 1.0), 1.0);
}
