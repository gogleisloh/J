#include "application.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <imgui.h>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

namespace application {

namespace {

constexpr uint32_t vertex_count = 24;
constexpr uint32_t index_count = 36;

struct Vertex {
	glm::vec3 position;
	glm::vec3 normal;
};

struct Uniforms {
	alignas(16) glm::mat4 model;
	alignas(16) glm::mat4 view;
	alignas(16) glm::mat4 proj;
	alignas(16) glm::mat4 normalMatrix;
	alignas(16) glm::vec4 cameraPos;
	alignas(16) glm::vec4 lightDir;
	alignas(16) glm::vec4 lightColor;
	alignas(16) glm::vec4 ambient;
	alignas(16) glm::vec4 albedo;
	alignas(16) glm::vec4 specular;
};

enum class Projection {
	Perspective,
	Orthographic,
};

Projection projection = Projection::Perspective;
glm::vec3 position{0.0f};
glm::vec3 rotation_degrees{0.0f};
glm::vec3 scale{1.0f};

glm::vec3 camera_position{0.0f, 0.0f, 4.0f};
float camera_yaw = -90.0f;
float camera_pitch = 0.0f;
float camera_fov = 60.0f;

glm::vec3 light_direction{0.5f, 1.0f, 0.7f};
glm::vec3 light_color{1.0f, 1.0f, 1.0f};
float light_intensity = 1.2f;
glm::vec3 ambient_color{0.12f, 0.12f, 0.12f};
glm::vec3 material_albedo{0.90f, 0.55f, 0.20f};
glm::vec3 material_specular{1.0f, 1.0f, 1.0f};
float material_shininess = 48.0f;

VkShaderModule vertex_shader = VK_NULL_HANDLE;
VkShaderModule fragment_shader = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;
VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = VK_NULL_HANDLE;
Uniforms* uniform_mapped = nullptr;

constexpr float half_x = 0.8f;
constexpr float half_y = 0.5f;
constexpr float half_z = 0.6f;

std::array<Vertex, vertex_count> vertices{};
std::array<uint32_t, index_count> indices{};

void buildParallelepiped() {
	struct Face {
		glm::vec3 normal;
		glm::vec3 corners[4];
	};

	const Face faces[6] = {
		{ { 0.0f, 0.0f, 1.0f},
		  { {-half_x, -half_y,  half_z}, { half_x, -half_y,  half_z},
			{ half_x,  half_y,  half_z}, {-half_x,  half_y,  half_z} } },
		{ { 0.0f, 0.0f,-1.0f},
		  { { half_x, -half_y, -half_z}, {-half_x, -half_y, -half_z},
			{-half_x,  half_y, -half_z}, { half_x,  half_y, -half_z} } },
		{ {-1.0f, 0.0f, 0.0f},
		  { {-half_x, -half_y, -half_z}, {-half_x, -half_y,  half_z},
			{-half_x,  half_y,  half_z}, {-half_x,  half_y, -half_z} } },
		{ { 1.0f, 0.0f, 0.0f},
		  { { half_x, -half_y,  half_z}, { half_x, -half_y, -half_z},
			{ half_x,  half_y, -half_z}, { half_x,  half_y,  half_z} } },
		{ { 0.0f, 1.0f, 0.0f},
		  { {-half_x,  half_y,  half_z}, { half_x,  half_y,  half_z},
			{ half_x,  half_y, -half_z}, {-half_x,  half_y, -half_z} } },
		{ { 0.0f,-1.0f, 0.0f},
		  { {-half_x, -half_y, -half_z}, { half_x, -half_y, -half_z},
			{ half_x, -half_y,  half_z}, {-half_x, -half_y,  half_z} } },
	};

	for (uint32_t face = 0; face < 6; ++face) {
		const uint32_t base_vertex = face * 4;
		for (uint32_t corner = 0; corner < 4; ++corner) {
			vertices[base_vertex + corner] = {faces[face].corners[corner], faces[face].normal};
		}

		const uint32_t base_index = face * 6;
		indices[base_index + 0] = base_vertex + 0;
		indices[base_index + 1] = base_vertex + 1;
		indices[base_index + 2] = base_vertex + 2;
		indices[base_index + 3] = base_vertex + 0;
		indices[base_index + 4] = base_vertex + 2;
		indices[base_index + 5] = base_vertex + 3;
	}
}

std::vector<char> readFile(const char* path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file.is_open()) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return {};
	}

	const std::streamsize size = file.tellg();
	if (size <= 0) {
		std::cerr << "Shader file is empty: " << path << '\n';
		return {};
	}

	std::vector<char> buffer(static_cast<size_t>(size));
	file.seekg(0);
	if (!file.read(buffer.data(), size)) {
		std::cerr << "Failed to read shader file: " << path << '\n';
		return {};
	}

	return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
	if (code.empty() || (code.size() % sizeof(uint32_t)) != 0) {
		std::cerr << "Invalid SPIR-V data\n";
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};

	VkShaderModule shader_module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &create_info, nullptr,
							 &shader_module) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shader module\n";
		return VK_NULL_HANDLE;
	}

	return shader_module;
}

VkBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
					  VmaAllocation& allocation, VmaAllocationInfo* allocation_info = nullptr) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	VmaAllocationCreateInfo allocation_create_info{};
	allocation_create_info.usage = VMA_MEMORY_USAGE_AUTO;
	allocation_create_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
	if (allocation_info != nullptr) {
		allocation_create_info.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT;
	}

	VkBuffer buffer = VK_NULL_HANDLE;
	if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info,
						&allocation_create_info, &buffer, &allocation,
						allocation_info) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return VK_NULL_HANDLE;
	}

	return buffer;
}

bool createVertexBuffer() {
	vertex_buffer = createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
								 vertex_allocation);
	if (vertex_buffer == VK_NULL_HANDLE) {
		return false;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(graphics::internal::context.allocator, vertex_allocation,
					 &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map vertex buffer\n";
		return false;
	}

	std::memcpy(mapped, vertices.data(), sizeof(vertices));
	vmaUnmapMemory(graphics::internal::context.allocator, vertex_allocation);
	return true;
}

bool createIndexBuffer() {
	index_buffer = createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
								index_allocation);
	if (index_buffer == VK_NULL_HANDLE) {
		return false;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(graphics::internal::context.allocator, index_allocation,
					 &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map index buffer\n";
		return false;
	}

	std::memcpy(mapped, indices.data(), sizeof(indices));
	vmaUnmapMemory(graphics::internal::context.allocator, index_allocation);
	return true;
}

bool createUniformBuffer() {
	VmaAllocationInfo allocation_info{};
	uniform_buffer = createBuffer(sizeof(Uniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
								  uniform_allocation, &allocation_info);
	if (uniform_buffer == VK_NULL_HANDLE) {
		return false;
	}

	uniform_mapped = static_cast<Uniforms*>(allocation_info.pMappedData);
	if (uniform_mapped == nullptr) {
		std::cerr << "Failed to map uniform buffer\n";
		return false;
	}

	return true;
}

bool createDescriptorSet() {
	const VkDescriptorSetLayoutBinding binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &binding,
	};

	if (vkCreateDescriptorSetLayout(graphics::internal::context.device, &layout_info, nullptr,
									&descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};

	if (vkCreateDescriptorPool(graphics::internal::context.device, &pool_info, nullptr,
							   &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkAllocateDescriptorSets(graphics::internal::context.device, &allocate_info,
								 &descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo buffer_info = {
		.buffer = uniform_buffer,
		.offset = 0,
		.range = sizeof(Uniforms),
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = descriptor_set,
		.dstBinding = 0,
		.dstArrayElement = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer_info,
	};

	vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
	return true;
}

bool createPipeline() {
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkCreatePipelineLayout(graphics::internal::context.device, &layout_info, nullptr,
							   &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
		return false;
	}

	const std::vector<char> vertex_code = readFile("shaders/simple.vert.spv");
	const std::vector<char> fragment_code = readFile("shaders/simple.frag.spv");
	if (vertex_code.empty() || fragment_code.empty()) {
		return false;
	}

	vertex_shader = createShaderModule(vertex_code);
	fragment_shader = createShaderModule(fragment_code);
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = static_cast<uint32_t>(sizeof(vertex_attributes) /
																 sizeof(vertex_attributes[0])),
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE,
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
		.depthBoundsTestEnable = VK_FALSE,
		.stencilTestEnable = VK_FALSE,
	};

	const VkPipelineColorBlendAttachmentState color_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
						  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable = VK_FALSE,
		.attachmentCount = 1,
		.pAttachments = &color_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = sizeof(shader_stages) / sizeof(shader_stages[0]),
		.pStages = shader_stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = graphics::internal::context.render_pass,
		.subpass = 0,
		.basePipelineHandle = VK_NULL_HANDLE,
		.basePipelineIndex = -1,
	};

	if (vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE, 1,
								  &pipeline_info, nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

void updateUniformBuffer(VkExtent2D extent) {
	const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);

	glm::mat4 model(1.0f);
	model = glm::translate(model, position);
	model = glm::rotate(model, glm::radians(rotation_degrees.z), glm::vec3(0.0f, 0.0f, 1.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.y), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.x), glm::vec3(1.0f, 0.0f, 0.0f));
	model = glm::scale(model, scale);

	const float yaw_rad = glm::radians(camera_yaw);
	const float pitch_rad = glm::radians(camera_pitch);
	const glm::vec3 forward = glm::normalize(glm::vec3(
		std::cos(yaw_rad) * std::cos(pitch_rad),
		std::sin(pitch_rad),
		std::sin(yaw_rad) * std::cos(pitch_rad)));
	const glm::mat4 view = glm::lookAt(camera_position, camera_position + forward,
									   glm::vec3(0.0f, 1.0f, 0.0f));

	glm::mat4 projection_matrix(1.0f);
	if (projection == Projection::Perspective) {
		projection_matrix = glm::perspective(glm::radians(camera_fov), aspect, 0.1f, 100.0f);
	} else {
		projection_matrix = glm::ortho(-3.5f * aspect, 3.5f * aspect, -3.5f, 3.5f,
									   0.1f, 100.0f);
	}
	projection_matrix[1][1] *= -1.0f;

	const glm::mat4 normal_matrix = glm::transpose(glm::inverse(model));
	const glm::vec3 light_dir = glm::normalize(light_direction);

	uniform_mapped->model = model;
	uniform_mapped->view = view;
	uniform_mapped->proj = projection_matrix;
	uniform_mapped->normalMatrix = normal_matrix;
	uniform_mapped->cameraPos = glm::vec4(camera_position, 1.0f);
	uniform_mapped->lightDir = glm::vec4(light_dir, 0.0f);
	uniform_mapped->lightColor = glm::vec4(light_color, light_intensity);
	uniform_mapped->ambient = glm::vec4(ambient_color, 1.0f);
	uniform_mapped->albedo = glm::vec4(material_albedo, 1.0f);
	uniform_mapped->specular = glm::vec4(material_specular, material_shininess);

	vmaFlushAllocation(graphics::internal::context.allocator, uniform_allocation, 0,
					   sizeof(Uniforms));
}

} // namespace

bool initialize() {
	buildParallelepiped();

	if (!createVertexBuffer()) {
		return false;
	}
	if (!createIndexBuffer()) {
		return false;
	}
	if (!createUniformBuffer()) {
		return false;
	}
	if (!createDescriptorSet()) {
		return false;
	}
	if (!createPipeline()) {
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;

	vkQueueWaitIdle(context.graphics_queue);

	if (uniform_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, uniform_buffer, uniform_allocation);
		uniform_buffer = VK_NULL_HANDLE;
		uniform_mapped = nullptr;
	}
	if (index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
		index_buffer = VK_NULL_HANDLE;
	}
	if (vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
		vertex_buffer = VK_NULL_HANDLE;
	}
	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		descriptor_pool = VK_NULL_HANDLE;
		descriptor_set = VK_NULL_HANDLE;
	}
	if (pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}
	if (descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
		descriptor_set_layout = VK_NULL_HANDLE;
	}
	if (vertex_shader != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vertex_shader = VK_NULL_HANDLE;
	}
	if (fragment_shader != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		fragment_shader = VK_NULL_HANDLE;
	}
}

void update(double time) {
	(void)time;

	ImGui::Begin("Lab 2 - Camera and Lighting");

	if (ImGui::CollapsingHeader("Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
		int projection_index = projection == Projection::Perspective ? 0 : 1;
		if (ImGui::RadioButton("Perspective", projection_index == 0)) {
			projection = Projection::Perspective;
		}
		ImGui::SameLine();
		if (ImGui::RadioButton("Orthographic", projection_index == 1)) {
			projection = Projection::Orthographic;
		}
	}

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Camera position", glm::value_ptr(camera_position), 0.05f);
		ImGui::SliderFloat("Yaw", &camera_yaw, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch", &camera_pitch, -89.0f, 89.0f);
		ImGui::SliderFloat("FOV", &camera_fov, 20.0f, 100.0f);
	}

	if (ImGui::CollapsingHeader("Object", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat3("Position", glm::value_ptr(position), -2.0f, 2.0f);
		ImGui::SliderFloat3("Rotation", glm::value_ptr(rotation_degrees), -180.0f, 180.0f);
		ImGui::SliderFloat3("Scale", glm::value_ptr(scale), 0.1f, 2.5f);
	}

	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat3("Light direction", glm::value_ptr(light_direction), -1.0f, 1.0f);
		ImGui::ColorEdit3("Light color", glm::value_ptr(light_color));
		ImGui::SliderFloat("Intensity", &light_intensity, 0.0f, 5.0f);
	}

	if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Albedo", glm::value_ptr(material_albedo));
		ImGui::ColorEdit3("Specular color", glm::value_ptr(material_specular));
		ImGui::SliderFloat("Shininess", &material_shininess, 1.0f, 256.0f);
		ImGui::ColorEdit3("Ambient", glm::value_ptr(ambient_color));
	}

	if (ImGui::Button("Reset")) {
		projection = Projection::Perspective;
		position = glm::vec3(0.0f);
		rotation_degrees = glm::vec3(0.0f);
		scale = glm::vec3(1.0f);
		camera_position = glm::vec3(0.0f, 0.0f, 4.0f);
		camera_yaw = -90.0f;
		camera_pitch = 0.0f;
		camera_fov = 60.0f;
		light_direction = glm::vec3(0.5f, 1.0f, 0.7f);
		light_color = glm::vec3(1.0f, 1.0f, 1.0f);
		light_intensity = 1.2f;
		ambient_color = glm::vec3(0.12f, 0.12f, 0.12f);
		material_albedo = glm::vec3(0.90f, 0.55f, 0.20f);
		material_specular = glm::vec3(1.0f, 1.0f, 1.0f);
		material_shininess = 48.0f;
	}

	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	updateUniformBuffer(context.swapchain_extent);

	VkClearValue clear_values[2]{};
	clear_values[0].color.float32[0] = 0.08f;
	clear_values[0].color.float32[1] = 0.09f;
	clear_values[0].color.float32[2] = 0.12f;
	clear_values[0].color.float32[3] = 1.0f;
	clear_values[1].depthStencil.depth = 1.0f;
	clear_values[1].depthStencil.stencil = 0;

	const VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {
			.offset = {0, 0},
			.extent = context.swapchain_extent,
		},
		.clearValueCount = sizeof(clear_values) / sizeof(clear_values[0]),
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};

	const VkRect2D scissor = {
		.offset = {0, 0},
		.extent = context.swapchain_extent,
	};

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
							pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);

	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &vertex_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
