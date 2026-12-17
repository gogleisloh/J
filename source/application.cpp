#include "application.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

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
constexpr uint32_t object_count = 1;
constexpr uint32_t object_index = 0;
constexpr const char* texture_path = "textures/brick_wall_001_diffuse_1k.jpg";

struct Vertex {
	glm::vec3 position;
	glm::vec3 normal;
	glm::vec2 uv;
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
uint8_t* uniform_mapped = nullptr;
uint32_t dynamic_alignment = 0;

VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_allocation = VK_NULL_HANDLE;
VkImageView texture_image_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;

VkCommandPool transfer_command_pool = VK_NULL_HANDLE;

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

	const glm::vec2 face_uvs[4] = {
		{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f},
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
			vertices[base_vertex + corner] = {
				faces[face].corners[corner], faces[face].normal, face_uvs[corner]
			};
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

bool createTransferCommandPool() {
	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = graphics::internal::context.graphics_queue_index,
	};

	return vkCreateCommandPool(graphics::internal::context.device, &pool_info, nullptr,
							   &transfer_command_pool) == VK_SUCCESS;
}

VkCommandBuffer beginSingleTimeCommands() {
	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = transfer_command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(graphics::internal::context.device, &allocate_info,
								 &command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to allocate transfer command buffer\n";
		return VK_NULL_HANDLE;
	}

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(command_buffer, &begin_info) != VK_SUCCESS) {
		std::cerr << "Failed to begin transfer command buffer\n";
		vkFreeCommandBuffers(graphics::internal::context.device, transfer_command_pool, 1,
							 &command_buffer);
		return VK_NULL_HANDLE;
	}

	return command_buffer;
}

void endSingleTimeCommands(VkCommandBuffer command_buffer) {
	vkEndCommandBuffer(command_buffer);

	const VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};
	if (vkQueueSubmit(graphics::internal::context.graphics_queue, 1, &submit_info,
					  VK_NULL_HANDLE) != VK_SUCCESS) {
		std::cerr << "Failed to submit transfer commands\n";
	}
	vkQueueWaitIdle(graphics::internal::context.graphics_queue);
	vkFreeCommandBuffers(graphics::internal::context.device, transfer_command_pool, 1,
						 &command_buffer);
}

VkBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
					  VmaAllocation& allocation, VmaAllocationInfo* allocation_info = nullptr,
					  bool host_visible = false) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	VmaAllocationCreateInfo allocation_create_info{};
	allocation_create_info.usage = host_visible ? VMA_MEMORY_USAGE_AUTO
											   : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (host_visible) {
		allocation_create_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		if (allocation_info != nullptr) {
			allocation_create_info.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT;
		}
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

bool copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize size) {
	const VkCommandBuffer command_buffer = beginSingleTimeCommands();
	if (command_buffer == VK_NULL_HANDLE) {
		return false;
	}

	const VkBufferCopy copy_region = {
		.srcOffset = 0,
		.dstOffset = 0,
		.size = size,
	};
	vkCmdCopyBuffer(command_buffer, source, destination, 1, &copy_region);
	endSingleTimeCommands(command_buffer);
	return true;
}

bool createVertexBuffer() {
	VmaAllocation staging_allocation = VK_NULL_HANDLE;
	VmaAllocationInfo staging_info{};
	const VkBuffer staging_buffer = createBuffer(sizeof(vertices), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
												staging_allocation, &staging_info, true);
	if (staging_buffer == VK_NULL_HANDLE) {
		return false;
	}

	std::memcpy(staging_info.pMappedData, vertices.data(), sizeof(vertices));
	vmaFlushAllocation(graphics::internal::context.allocator, staging_allocation, 0,
					   sizeof(vertices));

	vertex_buffer = createBuffer(sizeof(vertices),
								 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
								 vertex_allocation, nullptr, false);
	const bool success = vertex_buffer != VK_NULL_HANDLE &&
						 copyBuffer(staging_buffer, vertex_buffer, sizeof(vertices));
	vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer, staging_allocation);
	return success;
}

bool createIndexBuffer() {
	VmaAllocation staging_allocation = VK_NULL_HANDLE;
	VmaAllocationInfo staging_info{};
	const VkBuffer staging_buffer = createBuffer(sizeof(indices), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
												staging_allocation, &staging_info, true);
	if (staging_buffer == VK_NULL_HANDLE) {
		return false;
	}

	std::memcpy(staging_info.pMappedData, indices.data(), sizeof(indices));
	vmaFlushAllocation(graphics::internal::context.allocator, staging_allocation, 0,
					   sizeof(indices));

	index_buffer = createBuffer(sizeof(indices),
								VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
								index_allocation, nullptr, false);
	const bool success = index_buffer != VK_NULL_HANDLE &&
						 copyBuffer(staging_buffer, index_buffer, sizeof(indices));
	vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer, staging_allocation);
	return success;
}

bool createUniformBuffer() {
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
	const VkDeviceSize min_alignment = properties.limits.minUniformBufferOffsetAlignment == 0
										   ? 1
										   : properties.limits.minUniformBufferOffsetAlignment;
	const VkDeviceSize aligned_size = (sizeof(Uniforms) + min_alignment - 1) & ~(min_alignment - 1);
	dynamic_alignment = static_cast<uint32_t>(aligned_size);

	VmaAllocationInfo allocation_info{};
	uniform_buffer = createBuffer(static_cast<VkDeviceSize>(dynamic_alignment) * object_count,
								  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uniform_allocation,
								  &allocation_info, true);
	if (uniform_buffer == VK_NULL_HANDLE) {
		return false;
	}

	uniform_mapped = static_cast<uint8_t*>(allocation_info.pMappedData);
	if (uniform_mapped == nullptr) {
		std::cerr << "Failed to map uniform buffer\n";
		return false;
	}

	return true;
}

void transitionImageLayout(VkCommandBuffer command_buffer, VkImage image,
						   VkImageLayout old_layout, VkImageLayout new_layout) {
	VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	VkPipelineStageFlags source_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
	VkPipelineStageFlags destination_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
	if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED &&
		new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	} else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
			   new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		source_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		destination_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	}

	vkCmdPipelineBarrier(command_buffer, source_stage, destination_stage, 0, 0, nullptr, 0,
						 nullptr, 1, &barrier);
}

bool createTexture() {
	int width = 0;
	int height = 0;
	int channels = 0;
	stbi_uc* pixels = stbi_load(texture_path, &width, &height, &channels, STBI_rgb_alpha);
	if (pixels == nullptr) {
		std::cerr << "Failed to load texture: " << texture_path << '\n';
		return false;
	}

	const VkDeviceSize image_size = static_cast<VkDeviceSize>(width) * height * 4;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;
	VmaAllocationInfo staging_info{};
	const VkBuffer staging_buffer = createBuffer(image_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
												staging_allocation, &staging_info, true);
	if (staging_buffer == VK_NULL_HANDLE) {
		stbi_image_free(pixels);
		return false;
	}

	std::memcpy(staging_info.pMappedData, pixels, static_cast<size_t>(image_size));
	vmaFlushAllocation(graphics::internal::context.allocator, staging_allocation, 0, image_size);
	stbi_image_free(pixels);

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	VmaAllocationCreateInfo allocation_create_info{};
	allocation_create_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (vmaCreateImage(graphics::internal::context.allocator, &image_info, &allocation_create_info,
					   &texture_image, &texture_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan texture image\n";
		vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer, staging_allocation);
		return false;
	}

	const VkCommandBuffer command_buffer = beginSingleTimeCommands();
	if (command_buffer == VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer, staging_allocation);
		return false;
	}

	transitionImageLayout(command_buffer, texture_image, VK_IMAGE_LAYOUT_UNDEFINED,
						  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

	const VkBufferImageCopy copy_region = {
		.bufferOffset = 0,
		.bufferRowLength = 0,
		.bufferImageHeight = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageOffset = {0, 0, 0},
		.imageExtent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1},
	};
	vkCmdCopyBufferToImage(command_buffer, staging_buffer, texture_image,
						   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);
	transitionImageLayout(command_buffer, texture_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
						  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	endSingleTimeCommands(command_buffer);
	vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer, staging_allocation);

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	if (vkCreateImageView(graphics::internal::context.device, &view_info, nullptr,
						  &texture_image_view) != VK_SUCCESS) {
		std::cerr << "Failed to create texture image view\n";
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.mipLodBias = 0.0f,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_FALSE,
		.compareOp = VK_COMPARE_OP_ALWAYS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
		.unnormalizedCoordinates = VK_FALSE,
	};
	if (vkCreateSampler(graphics::internal::context.device, &sampler_info, nullptr,
						&texture_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create texture sampler\n";
		return false;
	}

	return true;
}

bool createDescriptorSet() {
	const VkDescriptorSetLayoutBinding bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(bindings) / sizeof(bindings[0]),
		.pBindings = bindings,
	};

	if (vkCreateDescriptorSetLayout(graphics::internal::context.device, &layout_info, nullptr,
									&descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
		},
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = sizeof(pool_sizes) / sizeof(pool_sizes[0]),
		.pPoolSizes = pool_sizes,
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

	const VkDescriptorImageInfo image_info = {
		.sampler = texture_sampler,
		.imageView = texture_image_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};

	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &buffer_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 1,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &image_info,
		},
	};

	vkUpdateDescriptorSets(graphics::internal::context.device,
						   sizeof(writes) / sizeof(writes[0]), writes, 0, nullptr);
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
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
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

	auto* uniforms = reinterpret_cast<Uniforms*>(uniform_mapped + object_index * dynamic_alignment);
	uniforms->model = model;
	uniforms->view = view;
	uniforms->proj = projection_matrix;
	uniforms->normalMatrix = normal_matrix;
	uniforms->cameraPos = glm::vec4(camera_position, 1.0f);
	uniforms->lightDir = glm::vec4(light_dir, 0.0f);
	uniforms->lightColor = glm::vec4(light_color, light_intensity);
	uniforms->ambient = glm::vec4(ambient_color, 1.0f);
	uniforms->albedo = glm::vec4(material_albedo, 1.0f);
	uniforms->specular = glm::vec4(material_specular, material_shininess);

	vmaFlushAllocation(graphics::internal::context.allocator, uniform_allocation,
					   object_index * dynamic_alignment, sizeof(Uniforms));
}

} // namespace

bool initialize() {
	buildParallelepiped();

	if (!createTransferCommandPool()) {
		return false;
	}
	if (!createVertexBuffer()) {
		return false;
	}
	if (!createIndexBuffer()) {
		return false;
	}
	if (!createUniformBuffer()) {
		return false;
	}
	if (!createTexture()) {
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

	if (texture_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture_sampler, nullptr);
		texture_sampler = VK_NULL_HANDLE;
	}
	if (texture_image_view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, texture_image_view, nullptr);
		texture_image_view = VK_NULL_HANDLE;
	}
	if (texture_image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture_image, texture_allocation);
		texture_image = VK_NULL_HANDLE;
		texture_allocation = VK_NULL_HANDLE;
	}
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
	if (transfer_command_pool != VK_NULL_HANDLE) {
		vkDestroyCommandPool(context.device, transfer_command_pool, nullptr);
		transfer_command_pool = VK_NULL_HANDLE;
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

	ImGui::Begin("Lab 3 - Texture mapping");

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
		ImGui::ColorEdit3("Specular color", glm::value_ptr(material_specular));
		ImGui::SliderFloat("Shininess", &material_shininess, 1.0f, 256.0f);
		ImGui::ColorEdit3("Ambient", glm::value_ptr(ambient_color));
	}

	if (ImGui::CollapsingHeader("Texture", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Text("Albedo: brick wall, 1024x1024");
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
	const uint32_t dynamic_offset = object_index * dynamic_alignment;
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
							pipeline_layout, 0, 1, &descriptor_set, 1, &dynamic_offset);

	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &vertex_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
