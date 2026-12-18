#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace n100 {

// ============================================================================
// Self-contained Vulkan 1.3/1.4 Compute ABI & UMA Zero-Copy Runner
// Loads libvulkan.so.1 dynamically via dlopen — zero dependency on vulkan.h!
// Selects Intel integrated GPU (ADL-N Xe-LP) with shaderIntegerDotProduct=true
// and allocates HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL UMA buffers.
// ============================================================================
namespace vk {
using VkResult = int32_t;
using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkStructureType = int32_t;

using VkInstance = struct VkInstance_T *;
using VkPhysicalDevice = struct VkPhysicalDevice_T *;
using VkDevice = struct VkDevice_T *;
using VkQueue = struct VkQueue_T *;
using VkCommandPool = struct VkCommandPool_T *;
using VkCommandBuffer = struct VkCommandBuffer_T *;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkFence = uint64_t;
using VkQueryPool = uint64_t;

constexpr VkStructureType STYPE_APPLICATION_INFO = 0;
constexpr VkStructureType STYPE_INSTANCE_CREATE_INFO = 1;
constexpr VkStructureType STYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr VkStructureType STYPE_DEVICE_CREATE_INFO = 3;
constexpr VkStructureType STYPE_SUBMIT_INFO = 4;
constexpr VkStructureType STYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr VkStructureType STYPE_FENCE_CREATE_INFO = 8;
constexpr VkStructureType STYPE_QUERY_POOL_CREATE_INFO = 11;
constexpr VkStructureType STYPE_BUFFER_CREATE_INFO = 12;
constexpr VkStructureType STYPE_SHADER_MODULE_CREATE_INFO = 16;
constexpr VkStructureType STYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr VkStructureType STYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr VkStructureType STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr VkStructureType STYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr VkStructureType STYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr VkStructureType STYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr VkStructureType STYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr VkStructureType STYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr VkStructureType STYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr VkStructureType STYPE_MEMORY_BARRIER = 46;
constexpr VkStructureType STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr VkStructureType STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53;

struct VkMemoryBarrier {
    VkStructureType sType;
    const void *pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
};

struct VkSpecializationMapEntry {
    uint32_t constantID;
    uint32_t offset;
    std::size_t size;
};

struct VkSpecializationInfo {
    uint32_t mapEntryCount;
    const VkSpecializationMapEntry *pMapEntries;
    std::size_t dataSize;
    const void *pData;
};

struct VkApplicationInfo {
    VkStructureType sType; const void *pNext;
    const char *pApplicationName; uint32_t applicationVersion;
    const char *pEngineName; uint32_t engineVersion;
    uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames;
};
struct VkPhysicalDeviceLimitsPrefix {
    uint32_t pad[101]; // offset to timestampPeriod (we read it cleanly via exact struct below)
};
struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t limits_and_sparse[1024];
};
struct VkQueueFamilyProperties {
    VkFlags queueFlags; uint32_t queueCount; uint32_t timestampValidBits; uint32_t minImgGran[3];
};
struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
};
struct VkPhysicalDeviceVulkan13Features {
    VkStructureType sType;
    void *pNext;
    VkBool32 robustImageAccess;
    VkBool32 inlineUniformBlock;
    VkBool32 descriptorBindingInlineUniformBlockUpdateAfterBind;
    VkBool32 pipelineCreationCacheControl;
    VkBool32 privateData;
    VkBool32 shaderDemoteToHelperInvocation;
    VkBool32 shaderTerminateInvocation;
    VkBool32 subgroupSizeControl;
    VkBool32 computeFullSubgroups;
    VkBool32 synchronization2;
    VkBool32 textureCompressionASTC_HDR;
    VkBool32 shaderZeroInitializeWorkgroupMemory;
    VkBool32 dynamicRendering;
    VkBool32 shaderIntegerDotProduct;
    VkBool32 maintenance4;
};
struct VkDeviceQueueCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    uint32_t queueFamilyIndex; uint32_t queueCount; const float *pQueuePriorities;
};
struct VkDeviceCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
};
struct VkBufferCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    VkDeviceSize size; VkFlags usage; uint32_t sharingMode;
    uint32_t queueFamilyIndexCount; const uint32_t *pQueueFamilyIndices;
};
struct VkMemoryRequirements { VkDeviceSize size; VkDeviceSize alignment; uint32_t memoryTypeBits; };
struct VkMemoryAllocateInfo { VkStructureType sType; const void *pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex; };
struct VkShaderModuleCreateInfo { VkStructureType sType; const void *pNext; VkFlags flags; std::size_t codeSize; const uint32_t *pCode; };
struct VkDescriptorSetLayoutBinding {
    uint32_t binding; uint32_t descriptorType; uint32_t descriptorCount; VkFlags stageFlags; const void *pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags; uint32_t bindingCount; const VkDescriptorSetLayoutBinding *pBindings;
};
struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset; uint32_t size; };
struct VkPipelineLayoutCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout *pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange *pPushConstantRanges;
};
struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    VkFlags stage; VkShaderModule module; const char *pName; const void *pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle; int32_t basePipelineIndex;
};
struct VkDescriptorPoolSize { uint32_t type; uint32_t descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    VkStructureType sType; const void *pNext; VkFlags flags;
    uint32_t maxSets; uint32_t poolSizeCount; const VkDescriptorPoolSize *pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    VkStructureType sType; const void *pNext; VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount; const VkDescriptorSetLayout *pSetLayouts;
};
struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset; VkDeviceSize range; };
struct VkWriteDescriptorSet {
    VkStructureType sType; const void *pNext; VkDescriptorSet dstSet; uint32_t dstBinding;
    uint32_t dstArrayElement; uint32_t descriptorCount; uint32_t descriptorType;
    const void *pImageInfo; const VkDescriptorBufferInfo *pBufferInfo; const void *pTexelBufferView;
};
struct VkCommandPoolCreateInfo { VkStructureType sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex; };
struct VkCommandBufferAllocateInfo { VkStructureType sType; const void *pNext; VkCommandPool commandPool; uint32_t level; uint32_t commandBufferCount; };
struct VkCommandBufferBeginInfo { VkStructureType sType; const void *pNext; VkFlags flags; const void *pInheritanceInfo; };
struct VkSubmitInfo {
    VkStructureType sType; const void *pNext;
    uint32_t waitSemaphoreCount; const uint64_t *pWaitSemaphores; const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount; const uint64_t *pSignalSemaphores;
};
struct VkFenceCreateInfo { VkStructureType sType; const void *pNext; VkFlags flags; };
struct VkQueryPoolCreateInfo { VkStructureType sType; const void *pNext; VkFlags flags; uint32_t queryType; uint32_t queryCount; VkFlags pipelineStatistics; };
} // namespace vk

struct UmaBuffer {
    vk::VkBuffer buffer = 0;
    vk::VkDeviceMemory memory = 0;
    void *mapped = nullptr;
    vk::VkDeviceSize size = 0;
};

struct ComputePipelineObj {
    vk::VkShaderModule shader = 0;
    vk::VkDescriptorSetLayout ds_layout = 0;
    vk::VkPipelineLayout pipe_layout = 0;
    vk::VkPipeline pipeline = 0;
    vk::VkDescriptorPool ds_pool = 0;
    vk::VkDescriptorSet ds = 0;
    std::vector<vk::VkDescriptorSet> ds_list;
    uint32_t num_bindings = 0;
};

class VulkanDp4aContext {
public:
    std::string device_name;
    bool initialized = false;

    VulkanDp4aContext() { init(); }
    ~VulkanDp4aContext() { shutdown(); }
    VulkanDp4aContext(const VulkanDp4aContext &) = delete;
    VulkanDp4aContext &operator=(const VulkanDp4aContext &) = delete;

    UmaBuffer create_uma_buffer(vk::VkDeviceSize bytes) {
        UmaBuffer ub;
        ub.size = bytes;
        vk::VkBufferCreateInfo bci{};
        bci.sType = vk::STYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = 0x80; // VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        bci.sharingMode = 0;
        check(vkCreateBuffer_(device_, &bci, nullptr, &ub.buffer), "vkCreateBuffer");

        vk::VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements_(device_, ub.buffer, &req);

        // Prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED | DEVICE_LOCAL (MemType 2 on ADL-N)
        uint32_t mem_idx = find_memory_type(req.memoryTypeBits, 0x0F);
        if (mem_idx == UINT32_MAX) mem_idx = find_memory_type(req.memoryTypeBits, 0x07);
        if (mem_idx == UINT32_MAX) mem_idx = find_memory_type(req.memoryTypeBits, 0x06);
        if (mem_idx == UINT32_MAX) throw std::runtime_error("No UMA host-visible memory type found");

        vk::VkMemoryAllocateInfo mai{};
        mai.sType = vk::STYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_idx;
        check(vkAllocateMemory_(device_, &mai, nullptr, &ub.memory), "vkAllocateMemory");
        check(vkBindBufferMemory_(device_, ub.buffer, ub.memory, 0), "vkBindBufferMemory");
        check(vkMapMemory_(device_, ub.memory, 0, bytes, 0, &ub.mapped), "vkMapMemory");
        std::memset(ub.mapped, 0, static_cast<std::size_t>(bytes));
        return ub;
    }

    void destroy_buffer(UmaBuffer &ub) {
        if (!device_) return;
        if (ub.mapped) { vkUnmapMemory_(device_, ub.memory); ub.mapped = nullptr; }
        if (ub.buffer) { vkDestroyBuffer_(device_, ub.buffer, nullptr); ub.buffer = 0; }
        if (ub.memory) { vkFreeMemory_(device_, ub.memory, nullptr); ub.memory = 0; }
    }

    ComputePipelineObj create_pipeline(
        const std::vector<uint32_t> &spirv,
        uint32_t num_bindings,
        uint32_t push_const_bytes,
        const vk::VkSpecializationInfo *spec_info = nullptr,
        uint32_t max_descriptor_sets = 1) {
        ComputePipelineObj p{};
        p.num_bindings = num_bindings;

        vk::VkShaderModuleCreateInfo smci{};
        smci.sType = vk::STYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spirv.size() * sizeof(uint32_t);
        smci.pCode = spirv.data();
        check(vkCreateShaderModule_(device_, &smci, nullptr, &p.shader), "vkCreateShaderModule");

        std::vector<vk::VkDescriptorSetLayoutBinding> binds(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            binds[i] = {i, 7 /* STORAGE_BUFFER */, 1, 0x20 /* COMPUTE_BIT */, nullptr};
        }
        vk::VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = vk::STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = num_bindings;
        dslci.pBindings = binds.data();
        check(vkCreateDescriptorSetLayout_(device_, &dslci, nullptr, &p.ds_layout), "vkCreateDescriptorSetLayout");

        vk::VkPushConstantRange pcr{0x20 /* COMPUTE_BIT */, 0, push_const_bytes};
        vk::VkPipelineLayoutCreateInfo plci{};
        plci.sType = vk::STYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.ds_layout;
        plci.pushConstantRangeCount = push_const_bytes > 0 ? 1 : 0;
        plci.pPushConstantRanges = push_const_bytes > 0 ? &pcr : nullptr;
        check(vkCreatePipelineLayout_(device_, &plci, nullptr, &p.pipe_layout), "vkCreatePipelineLayout");

        vk::VkComputePipelineCreateInfo cpci{};
        cpci.sType = vk::STYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = vk::STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = 0x20; // COMPUTE_BIT
        cpci.stage.module = p.shader;
        cpci.stage.pName = "main";
        cpci.stage.pSpecializationInfo = spec_info;
        cpci.layout = p.pipe_layout;
        cpci.basePipelineIndex = -1;
        check(vkCreateComputePipelines_(device_, 0, 1, &cpci, nullptr, &p.pipeline), "vkCreateComputePipelines");

        vk::VkDescriptorPoolSize dps{7 /* STORAGE_BUFFER */, num_bindings * max_descriptor_sets};
        vk::VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = vk::STYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = max_descriptor_sets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        check(vkCreateDescriptorPool_(device_, &dpci, nullptr, &p.ds_pool), "vkCreateDescriptorPool");

        p.ds_list.resize(max_descriptor_sets, 0);
        std::vector<vk::VkDescriptorSetLayout> layouts(max_descriptor_sets, p.ds_layout);
        vk::VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = vk::STYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = p.ds_pool;
        dsai.descriptorSetCount = max_descriptor_sets;
        dsai.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets_(device_, &dsai, p.ds_list.data()), "vkAllocateDescriptorSets");
        p.ds = p.ds_list[0];
        return p;
    }

    void bind_buffers_at(const ComputePipelineObj &p, uint32_t set_idx, const std::vector<const UmaBuffer *> &bufs) {
        std::vector<vk::VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<vk::VkWriteDescriptorSet> writes(bufs.size());
        for (std::size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = {bufs[i]->buffer, 0, bufs[i]->size};
            writes[i] = {};
            writes[i].sType = vk::STYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = p.ds_list[set_idx];
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = 7; // STORAGE_BUFFER
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets_(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    void begin_batch() {
        check(vkResetCommandBuffer_(cmd_buf_, 0), "vkResetCommandBuffer");
        vk::VkCommandBufferBeginInfo bi{};
        bi.sType = vk::STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = 1; // ONE_TIME_SUBMIT_BIT
        check(vkBeginCommandBuffer_(cmd_buf_, &bi), "vkBeginCommandBuffer");
    }

    void cmd_dispatch(
        const ComputePipelineObj &p, uint32_t set_idx,
        const void *push_data, uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz) {
        vkCmdBindPipeline_(cmd_buf_, 1 /* COMPUTE */, p.pipeline);
        vkCmdBindDescriptorSets_(cmd_buf_, 1 /* COMPUTE */, p.pipe_layout, 0, 1, &p.ds_list[set_idx], 0, nullptr);
        if (push_bytes > 0) {
            vkCmdPushConstants_(cmd_buf_, p.pipe_layout, 0x20 /* COMPUTE */, 0, push_bytes, push_data);
        }
        vkCmdDispatch_(cmd_buf_, gx, gy, gz);
    }

    void cmd_compute_barrier() {
        vk::VkMemoryBarrier mb{};
        mb.sType = vk::STYPE_MEMORY_BARRIER;
        mb.srcAccessMask = 0x40; // SHADER_WRITE_BIT
        mb.dstAccessMask = 0x20; // SHADER_READ_BIT
        vkCmdPipelineBarrier_(cmd_buf_, 0x800 /* COMPUTE_SHADER_BIT */, 0x800 /* COMPUTE_SHADER_BIT */,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void end_and_submit_batch() {
        check(vkEndCommandBuffer_(cmd_buf_), "vkEndCommandBuffer");
        check(vkResetFences_(device_, 1, &fence_), "vkResetFences");
        vk::VkSubmitInfo si{};
        si.sType = vk::STYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf_;
        check(vkQueueSubmit_(queue_, 1, &si, fence_), "vkQueueSubmit");
        check(vkWaitForFences_(device_, 1, &fence_, 1, UINT64_MAX), "vkWaitForFences");
    }

    void destroy_pipeline(ComputePipelineObj &p) {
        if (!device_) return;
        if (p.ds_pool) vkDestroyDescriptorPool_(device_, p.ds_pool, nullptr);
        if (p.pipeline) vkDestroyPipeline_(device_, p.pipeline, nullptr);
        if (p.pipe_layout) vkDestroyPipelineLayout_(device_, p.pipe_layout, nullptr);
        if (p.ds_layout) vkDestroyDescriptorSetLayout_(device_, p.ds_layout, nullptr);
        if (p.shader) vkDestroyShaderModule_(device_, p.shader, nullptr);
        p = {};
    }

    void bind_buffers(const ComputePipelineObj &p, const std::vector<const UmaBuffer *> &bufs) {
        std::vector<vk::VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<vk::VkWriteDescriptorSet> writes(bufs.size());
        for (std::size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = {bufs[i]->buffer, 0, bufs[i]->size};
            writes[i] = {};
            writes[i].sType = vk::STYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = p.ds;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = 7; // STORAGE_BUFFER
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets_(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    // Dispatches compute shader and waits on fence. Returns pure host wall-clock in seconds.
    void dispatch_sync(
        const ComputePipelineObj &p,
        const void *push_data, uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz) {
        check(vkResetCommandBuffer_(cmd_buf_, 0), "vkResetCommandBuffer");
        vk::VkCommandBufferBeginInfo bi{};
        bi.sType = vk::STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = 1; // ONE_TIME_SUBMIT_BIT
        check(vkBeginCommandBuffer_(cmd_buf_, &bi), "vkBeginCommandBuffer");
        vkCmdBindPipeline_(cmd_buf_, 1 /* COMPUTE */, p.pipeline);
        vkCmdBindDescriptorSets_(cmd_buf_, 1 /* COMPUTE */, p.pipe_layout, 0, 1, &p.ds, 0, nullptr);
        if (push_bytes > 0) {
            vkCmdPushConstants_(cmd_buf_, p.pipe_layout, 0x20 /* COMPUTE */, 0, push_bytes, push_data);
        }
        vkCmdDispatch_(cmd_buf_, gx, gy, gz);
        check(vkEndCommandBuffer_(cmd_buf_), "vkEndCommandBuffer");

        check(vkResetFences_(device_, 1, &fence_), "vkResetFences");
        vk::VkSubmitInfo si{};
        si.sType = vk::STYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf_;
        check(vkQueueSubmit_(queue_, 1, &si, fence_), "vkQueueSubmit");
        check(vkWaitForFences_(device_, 1, &fence_, 1, UINT64_MAX), "vkWaitForFences");
    }

private:
    static void check(vk::VkResult r, const char *fn) {
        if (r != 0) throw std::runtime_error(std::string(fn) + " failed with VkResult=" + std::to_string(r));
    }

    uint32_t find_memory_type(uint32_t type_bits, uint32_t req_flags) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_bits & (1U << i)) && ((mem_props_.memoryTypes[i].propertyFlags & req_flags) == req_flags)) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    void init() {
#if defined(__APPLE__)
        throw std::runtime_error("Intel UHD Xe-LP Vulkan DP4A prefill is not supported on macOS (CPU path will be used)");
#else
        lib_ = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) throw std::runtime_error("Cannot dlopen libvulkan.so.1");
#endif
        auto get_iproc = reinterpret_cast<void *(*)(vk::VkInstance, const char *)>(dlsym(lib_, "vkGetInstanceProcAddr"));

        auto vkCreateInstance = reinterpret_cast<vk::VkResult (*)(const vk::VkInstanceCreateInfo *, const void *, vk::VkInstance *)>(get_iproc(nullptr, "vkCreateInstance"));
        vk::VkApplicationInfo app{vk::STYPE_APPLICATION_INFO, nullptr, "n100_etap2", 1, "n100", 1, (1U << 22) | (3U << 12)};
        vk::VkInstanceCreateInfo ici{vk::STYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
        check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

        auto load_i = [&](const char *name) { return get_iproc(instance_, name); };
        vkDestroyInstance_ = reinterpret_cast<decltype(vkDestroyInstance_)>(load_i("vkDestroyInstance"));
        auto vkEnumPhys = reinterpret_cast<vk::VkResult (*)(vk::VkInstance, uint32_t *, vk::VkPhysicalDevice *)>(load_i("vkEnumeratePhysicalDevices"));
        auto vkGetProps = reinterpret_cast<void (*)(vk::VkPhysicalDevice, vk::VkPhysicalDeviceProperties *)>(load_i("vkGetPhysicalDeviceProperties"));
        auto vkGetQProps = reinterpret_cast<void (*)(vk::VkPhysicalDevice, uint32_t *, vk::VkQueueFamilyProperties *)>(load_i("vkGetPhysicalDeviceQueueFamilyProperties"));
        auto vkGetMProps = reinterpret_cast<void (*)(vk::VkPhysicalDevice, vk::VkPhysicalDeviceMemoryProperties *)>(load_i("vkGetPhysicalDeviceMemoryProperties"));
        auto vkCreateDev = reinterpret_cast<vk::VkResult (*)(vk::VkPhysicalDevice, const vk::VkDeviceCreateInfo *, const void *, vk::VkDevice *)>(load_i("vkCreateDevice"));
        auto get_dproc = reinterpret_cast<void *(*)(vk::VkDevice, const char *)>(load_i("vkGetDeviceProcAddr"));

        uint32_t cnt = 0;
        vkEnumPhys(instance_, &cnt, nullptr);
        std::vector<vk::VkPhysicalDevice> devs(cnt);
        vkEnumPhys(instance_, &cnt, devs.data());

        for (auto d : devs) {
            vk::VkPhysicalDeviceProperties props{};
            vkGetProps(d, &props);
            if (props.deviceType == 1 /* INTEGRATED_GPU */ && props.vendorID == 0x8086) {
                phys_ = d;
                device_name = props.deviceName;
                break;
            }
        }
        if (!phys_) throw std::runtime_error("Intel integrated GPU not found in Vulkan");

        vkGetMProps(phys_, &mem_props_);
        uint32_t qc = 0;
        vkGetQProps(phys_, &qc, nullptr);
        std::vector<vk::VkQueueFamilyProperties> qp(qc);
        vkGetQProps(phys_, &qc, qp.data());
        for (uint32_t i = 0; i < qc; ++i) {
            if (qp[i].queueFlags & 2 /* COMPUTE_BIT */) { queue_family_ = i; break; }
        }

        float prio = 1.0f;
        vk::VkDeviceQueueCreateInfo qci{vk::STYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, queue_family_, 1, &prio};
        vk::VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = vk::STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.shaderIntegerDotProduct = 1; // Enable native DP4A OpSDot / OpSUDot!
        vk::VkDeviceCreateInfo dci{vk::STYPE_DEVICE_CREATE_INFO, &f13, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
        check(vkCreateDev(phys_, &dci, nullptr, &device_), "vkCreateDevice");

        auto load_d = [&](const char *name) { return get_dproc(device_, name); };
        vkDestroyDevice_ = reinterpret_cast<decltype(vkDestroyDevice_)>(load_d("vkDestroyDevice"));
        vkGetDeviceQueue_ = reinterpret_cast<decltype(vkGetDeviceQueue_)>(load_d("vkGetDeviceQueue"));
        vkCreateBuffer_ = reinterpret_cast<decltype(vkCreateBuffer_)>(load_d("vkCreateBuffer"));
        vkDestroyBuffer_ = reinterpret_cast<decltype(vkDestroyBuffer_)>(load_d("vkDestroyBuffer"));
        vkGetBufferMemoryRequirements_ = reinterpret_cast<decltype(vkGetBufferMemoryRequirements_)>(load_d("vkGetBufferMemoryRequirements"));
        vkAllocateMemory_ = reinterpret_cast<decltype(vkAllocateMemory_)>(load_d("vkAllocateMemory"));
        vkFreeMemory_ = reinterpret_cast<decltype(vkFreeMemory_)>(load_d("vkFreeMemory"));
        vkBindBufferMemory_ = reinterpret_cast<decltype(vkBindBufferMemory_)>(load_d("vkBindBufferMemory"));
        vkMapMemory_ = reinterpret_cast<decltype(vkMapMemory_)>(load_d("vkMapMemory"));
        vkUnmapMemory_ = reinterpret_cast<decltype(vkUnmapMemory_)>(load_d("vkUnmapMemory"));
        vkCreateShaderModule_ = reinterpret_cast<decltype(vkCreateShaderModule_)>(load_d("vkCreateShaderModule"));
        vkDestroyShaderModule_ = reinterpret_cast<decltype(vkDestroyShaderModule_)>(load_d("vkDestroyShaderModule"));
        vkCreateDescriptorSetLayout_ = reinterpret_cast<decltype(vkCreateDescriptorSetLayout_)>(load_d("vkCreateDescriptorSetLayout"));
        vkDestroyDescriptorSetLayout_ = reinterpret_cast<decltype(vkDestroyDescriptorSetLayout_)>(load_d("vkDestroyDescriptorSetLayout"));
        vkCreatePipelineLayout_ = reinterpret_cast<decltype(vkCreatePipelineLayout_)>(load_d("vkCreatePipelineLayout"));
        vkDestroyPipelineLayout_ = reinterpret_cast<decltype(vkDestroyPipelineLayout_)>(load_d("vkDestroyPipelineLayout"));
        vkCreateComputePipelines_ = reinterpret_cast<decltype(vkCreateComputePipelines_)>(load_d("vkCreateComputePipelines"));
        vkDestroyPipeline_ = reinterpret_cast<decltype(vkDestroyPipeline_)>(load_d("vkDestroyPipeline"));
        vkCreateDescriptorPool_ = reinterpret_cast<decltype(vkCreateDescriptorPool_)>(load_d("vkCreateDescriptorPool"));
        vkDestroyDescriptorPool_ = reinterpret_cast<decltype(vkDestroyDescriptorPool_)>(load_d("vkDestroyDescriptorPool"));
        vkAllocateDescriptorSets_ = reinterpret_cast<decltype(vkAllocateDescriptorSets_)>(load_d("vkAllocateDescriptorSets"));
        vkUpdateDescriptorSets_ = reinterpret_cast<decltype(vkUpdateDescriptorSets_)>(load_d("vkUpdateDescriptorSets"));
        vkCreateCommandPool_ = reinterpret_cast<decltype(vkCreateCommandPool_)>(load_d("vkCreateCommandPool"));
        vkDestroyCommandPool_ = reinterpret_cast<decltype(vkDestroyCommandPool_)>(load_d("vkDestroyCommandPool"));
        vkAllocateCommandBuffers_ = reinterpret_cast<decltype(vkAllocateCommandBuffers_)>(load_d("vkAllocateCommandBuffers"));
        vkResetCommandBuffer_ = reinterpret_cast<decltype(vkResetCommandBuffer_)>(load_d("vkResetCommandBuffer"));
        vkBeginCommandBuffer_ = reinterpret_cast<decltype(vkBeginCommandBuffer_)>(load_d("vkBeginCommandBuffer"));
        vkEndCommandBuffer_ = reinterpret_cast<decltype(vkEndCommandBuffer_)>(load_d("vkEndCommandBuffer"));
        vkCmdBindPipeline_ = reinterpret_cast<decltype(vkCmdBindPipeline_)>(load_d("vkCmdBindPipeline"));
        vkCmdBindDescriptorSets_ = reinterpret_cast<decltype(vkCmdBindDescriptorSets_)>(load_d("vkCmdBindDescriptorSets"));
        vkCmdPushConstants_ = reinterpret_cast<decltype(vkCmdPushConstants_)>(load_d("vkCmdPushConstants"));
        vkCmdDispatch_ = reinterpret_cast<decltype(vkCmdDispatch_)>(load_d("vkCmdDispatch"));
        vkCmdPipelineBarrier_ = reinterpret_cast<decltype(vkCmdPipelineBarrier_)>(load_d("vkCmdPipelineBarrier"));
        vkQueueSubmit_ = reinterpret_cast<decltype(vkQueueSubmit_)>(load_d("vkQueueSubmit"));
        vkCreateFence_ = reinterpret_cast<decltype(vkCreateFence_)>(load_d("vkCreateFence"));
        vkDestroyFence_ = reinterpret_cast<decltype(vkDestroyFence_)>(load_d("vkDestroyFence"));
        vkResetFences_ = reinterpret_cast<decltype(vkResetFences_)>(load_d("vkResetFences"));
        vkWaitForFences_ = reinterpret_cast<decltype(vkWaitForFences_)>(load_d("vkWaitForFences"));

        vkGetDeviceQueue_(device_, queue_family_, 0, &queue_);
        vk::VkCommandPoolCreateInfo cpci{vk::STYPE_COMMAND_POOL_CREATE_INFO, nullptr, 2 /* RESET_COMMAND_BUFFER_BIT */, queue_family_};
        check(vkCreateCommandPool_(device_, &cpci, nullptr, &cmd_pool_), "vkCreateCommandPool");
        vk::VkCommandBufferAllocateInfo cbai{vk::STYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, 0, 1};
        check(vkAllocateCommandBuffers_(device_, &cbai, &cmd_buf_), "vkAllocateCommandBuffers");
        vk::VkFenceCreateInfo fci{vk::STYPE_FENCE_CREATE_INFO, nullptr, 0};
        check(vkCreateFence_(device_, &fci, nullptr, &fence_), "vkCreateFence");
        initialized = true;
    }

    void shutdown() {
        if (device_) {
            if (fence_) vkDestroyFence_(device_, fence_, nullptr);
            if (cmd_pool_) vkDestroyCommandPool_(device_, cmd_pool_, nullptr);
            vkDestroyDevice_(device_, nullptr);
            device_ = nullptr;
        }
        if (instance_) {
            vkDestroyInstance_(instance_, nullptr);
            instance_ = nullptr;
        }
        if (lib_) { dlclose(lib_); lib_ = nullptr; }
    }

    void *lib_ = nullptr;
    vk::VkInstance instance_ = nullptr;
    vk::VkPhysicalDevice phys_ = nullptr;
    vk::VkDevice device_ = nullptr;
    vk::VkQueue queue_ = nullptr;
    vk::VkCommandPool cmd_pool_ = nullptr;
    vk::VkCommandBuffer cmd_buf_ = nullptr;
    vk::VkFence fence_ = 0;
    uint32_t queue_family_ = 0;
    vk::VkPhysicalDeviceMemoryProperties mem_props_{};

    void (*vkDestroyInstance_)(vk::VkInstance, const void *) = nullptr;
    void (*vkDestroyDevice_)(vk::VkDevice, const void *) = nullptr;
    void (*vkGetDeviceQueue_)(vk::VkDevice, uint32_t, uint32_t, vk::VkQueue *) = nullptr;
    vk::VkResult (*vkCreateBuffer_)(vk::VkDevice, const vk::VkBufferCreateInfo *, const void *, vk::VkBuffer *) = nullptr;
    void (*vkDestroyBuffer_)(vk::VkDevice, vk::VkBuffer, const void *) = nullptr;
    void (*vkGetBufferMemoryRequirements_)(vk::VkDevice, vk::VkBuffer, vk::VkMemoryRequirements *) = nullptr;
    vk::VkResult (*vkAllocateMemory_)(vk::VkDevice, const vk::VkMemoryAllocateInfo *, const void *, vk::VkDeviceMemory *) = nullptr;
    void (*vkFreeMemory_)(vk::VkDevice, vk::VkDeviceMemory, const void *) = nullptr;
    vk::VkResult (*vkBindBufferMemory_)(vk::VkDevice, vk::VkBuffer, vk::VkDeviceMemory, vk::VkDeviceSize) = nullptr;
    vk::VkResult (*vkMapMemory_)(vk::VkDevice, vk::VkDeviceMemory, vk::VkDeviceSize, vk::VkDeviceSize, vk::VkFlags, void **) = nullptr;
    void (*vkUnmapMemory_)(vk::VkDevice, vk::VkDeviceMemory) = nullptr;
    vk::VkResult (*vkCreateShaderModule_)(vk::VkDevice, const vk::VkShaderModuleCreateInfo *, const void *, vk::VkShaderModule *) = nullptr;
    void (*vkDestroyShaderModule_)(vk::VkDevice, vk::VkShaderModule, const void *) = nullptr;
    vk::VkResult (*vkCreateDescriptorSetLayout_)(vk::VkDevice, const vk::VkDescriptorSetLayoutCreateInfo *, const void *, vk::VkDescriptorSetLayout *) = nullptr;
    void (*vkDestroyDescriptorSetLayout_)(vk::VkDevice, vk::VkDescriptorSetLayout, const void *) = nullptr;
    vk::VkResult (*vkCreatePipelineLayout_)(vk::VkDevice, const vk::VkPipelineLayoutCreateInfo *, const void *, vk::VkPipelineLayout *) = nullptr;
    void (*vkDestroyPipelineLayout_)(vk::VkDevice, vk::VkPipelineLayout, const void *) = nullptr;
    vk::VkResult (*vkCreateComputePipelines_)(vk::VkDevice, uint64_t, uint32_t, const vk::VkComputePipelineCreateInfo *, const void *, vk::VkPipeline *) = nullptr;
    void (*vkDestroyPipeline_)(vk::VkDevice, vk::VkPipeline, const void *) = nullptr;
    vk::VkResult (*vkCreateDescriptorPool_)(vk::VkDevice, const vk::VkDescriptorPoolCreateInfo *, const void *, vk::VkDescriptorPool *) = nullptr;
    void (*vkDestroyDescriptorPool_)(vk::VkDevice, vk::VkDescriptorPool, const void *) = nullptr;
    vk::VkResult (*vkAllocateDescriptorSets_)(vk::VkDevice, const vk::VkDescriptorSetAllocateInfo *, vk::VkDescriptorSet *) = nullptr;
    void (*vkUpdateDescriptorSets_)(vk::VkDevice, uint32_t, const vk::VkWriteDescriptorSet *, uint32_t, const void *) = nullptr;
    vk::VkResult (*vkCreateCommandPool_)(vk::VkDevice, const vk::VkCommandPoolCreateInfo *, const void *, vk::VkCommandPool *) = nullptr;
    void (*vkDestroyCommandPool_)(vk::VkDevice, vk::VkCommandPool, const void *) = nullptr;
    vk::VkResult (*vkAllocateCommandBuffers_)(vk::VkDevice, const vk::VkCommandBufferAllocateInfo *, vk::VkCommandBuffer *) = nullptr;
    vk::VkResult (*vkResetCommandBuffer_)(vk::VkCommandBuffer, vk::VkFlags) = nullptr;
    vk::VkResult (*vkBeginCommandBuffer_)(vk::VkCommandBuffer, const vk::VkCommandBufferBeginInfo *) = nullptr;
    vk::VkResult (*vkEndCommandBuffer_)(vk::VkCommandBuffer) = nullptr;
    void (*vkCmdBindPipeline_)(vk::VkCommandBuffer, uint32_t, vk::VkPipeline) = nullptr;
    void (*vkCmdBindDescriptorSets_)(vk::VkCommandBuffer, uint32_t, vk::VkPipelineLayout, uint32_t, uint32_t, const vk::VkDescriptorSet *, uint32_t, const uint32_t *) = nullptr;
    void (*vkCmdPushConstants_)(vk::VkCommandBuffer, vk::VkPipelineLayout, vk::VkFlags, uint32_t, uint32_t, const void *) = nullptr;
    void (*vkCmdDispatch_)(vk::VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*vkCmdPipelineBarrier_)(vk::VkCommandBuffer, vk::VkFlags, vk::VkFlags, vk::VkFlags, uint32_t, const vk::VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *) = nullptr;
    vk::VkResult (*vkQueueSubmit_)(vk::VkQueue, uint32_t, const vk::VkSubmitInfo *, vk::VkFence) = nullptr;
    vk::VkResult (*vkCreateFence_)(vk::VkDevice, const vk::VkFenceCreateInfo *, const void *, vk::VkFence *) = nullptr;
    void (*vkDestroyFence_)(vk::VkDevice, vk::VkFence, const void *) = nullptr;
    vk::VkResult (*vkResetFences_)(vk::VkDevice, uint32_t, const vk::VkFence *) = nullptr;
    vk::VkResult (*vkWaitForFences_)(vk::VkDevice, uint32_t, const vk::VkFence *, vk::VkBool32, uint64_t) = nullptr;
};

// Pack ternary W[M, K] into transposed W_packed[K/16, M] uint32_t for coalesced Xe-LP G2 loads.
inline void pack_igpu_w2_transposed(const int8_t *w, uint32_t *dst, int M, int K) {
    const int kc = K / 16;
    for (int c = 0; c < kc; ++c) {
        for (int m = 0; m < M; ++m) {
            const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K) + c * 16;
            uint32_t word = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = static_cast<uint32_t>(row[j + 0]  + 1);
                const uint32_t b1 = static_cast<uint32_t>(row[j + 4]  + 1);
                const uint32_t b2 = static_cast<uint32_t>(row[j + 8]  + 1);
                const uint32_t b3 = static_cast<uint32_t>(row[j + 12] + 1);
                const uint32_t byte_j = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
                word |= (byte_j << (j * 8));
            }
            dst[static_cast<std::size_t>(c) * static_cast<std::size_t>(M) + static_cast<std::size_t>(m)] = word;
        }
    }
}

} // namespace n100
