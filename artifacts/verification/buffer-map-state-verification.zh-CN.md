# 缓冲映射状态校验组件验收记录

## 交付内容

- 渲染层可直接调用的组件：`wgpu/src/util/buffer_map_state.rs`
  - `BufferMapState`：`Unmapped`、`Mapping`、`Mapped`、`DuplicateMapping` 四类判定。
  - `BufferMapStateValidator`：单缓冲状态机、生成代次、范围/模式/别名校验和有界视图记录。
  - `BufferMapStateTable`：固定容量的缓冲状态表，满员返回 `StateTableFull`，不为伪造键创建状态。
  - `BufferMapValidationMetrics`：重复映射、越界、状态、模式、冲突、容量和陈旧代次拒绝计数。
  - `BufferMapViewLease` / `BufferMapViewToken`：RAII 视图记录和提前释放后的陈旧令牌防护。
- 公开导出：`wgpu/src/util/mod.rs:19`，路径为 `wgpu::util::{BufferMapStateTable, BufferMapStateValidator, ...}`。
- 生产路径接入：`wgpu/src/api/buffer.rs`
  - `BufferSlice::map_async` 使用 `begin_map` / `complete_map` / `abort_map` 驱动状态代次。
  - `get_mapped_range` / `get_mapped_range_mut` 在取得后端映射后调用组件校验并保存视图令牌。
  - `BufferView` / `BufferViewMut` Drop 时按令牌释放记录。
  - `MapContext` 不再使用额外的外层互斥锁，只保留设备缓冲弱引用注册表。
- 单元测试：`wgpu/src/util/buffer_map_state.rs:950`，9 个测试覆盖四态、越界/溢出、模式/别名、提前释放、硬上限和并发。
- 公开集成测试：`tests/tests/wgpu-validation/api/buffer_map_state_validator.rs:1`，4 个测试覆盖公开 API、表上限/伪造键、陈旧读回代次和 100 线程同表。
- 性能对比示例：`wgpu/examples/buffer_map_state_perf.rs:1`，对比旧 `MapContext` 同锁/同扫描模型。
- Changelog：`changelog.d/buffer-map-state-validator.md:1`。

## 需求映射

- 未映射：新验证器为 `Unmapped`；未映射获取视图返回 `NotMapped`。
- 映射中：接受请求后为 `Mapping`；完成前获取视图返回 `MappingInProgress`；重复请求返回 `DuplicateMapping`。
- 已映射：后端回调成功后转为 `Mapped`；校验包含范围、模式和 Rust 别名规则。
- 重复映射：`Mapping` 或 `Mapped` 下再次 `begin_map` 均返回 `DuplicateMapping`，不改变当前代次，并递增可观测计数。
- 越界范围：所有端点使用 `checked_add` 和显式上下界检查；组件不接触指针，不存在组件内越界访问。
- 并发映射：状态转换在 `wgpu_sync::Mutex` 临界区内线性化；32 线程 × 64 轮突发测试断言每轮恰好一个赢家。
- 提前释放：`release_mapping` 递增 generation 并清空视图表；旧 ticket 完成返回 `StaleGeneration`，旧 token 释放为安全空操作。
- 硬上限：`BufferMapStateTable::with_capacity` 分配固定容量且不增长；每个验证器的视图记录数由 `BufferMapLimits::max_view_records` 限制。
- 无数据竞争：共享状态位于互斥锁后，指标使用原子量；新增模块无 `unsafe`，原生 `Buffer: Send + Sync` 静态断言随测试编译通过。
- 开销：成功热路径无堆分配；热方法使用 `#[inline(always)]`，去除冗余 `Range` 克隆；生产路径相比旧 `MapContext` 没有增加第二把状态锁。

## 已执行检查

```bash
cargo fmt -p wgpu -p wgpu-test -- --check
cargo clippy -p wgpu --all-targets -- -D warnings
cargo clippy -p wgpu-test --test wgpu-validation -- -D warnings
cargo check -p wgpu --no-default-features
cargo test -p wgpu --lib
cargo test -p wgpu --lib buffer_map_state --release
cargo test -p wgpu-test --test wgpu-validation buffer_map
cargo test -p wgpu-test --test wgpu-validation
cargo xtask changelog preview buffer-map-state-validator
```

结果：

- `cargo fmt --check`：通过。
- `wgpu` 全目标 Clippy（`-D warnings`）：通过。
- `wgpu-validation` 测试目标 Clippy（`-D warnings`）：通过。
- `wgpu --no-default-features` check：通过。
- `wgpu` 库单测：23 passed, 0 failed，其中组件 9 个全部通过。
- Release 组件单测：9 passed, 0 failed。
- `buffer_map` 过滤测试：18 passed, 0 failed（4 个新集成测试 + 14 个既有缓冲映射测试，含 25,000 轮 map/unmap 竞态回归）。
- 完整 `wgpu-validation`：147 passed, 0 failed。
- Changelog preview：通过。

完整日志保存在本目录：

- `component-unit-tests.log`
- `component-unit-tests-release.log`
- `wgpu-lib-tests.log`
- `buffer-mapping-integration-tests.log`
- `wgpu-validation-all.log`
- `clippy-wgpu.log`
- `clippy-wgpu-validation.log`
- `no-default-features-check.log`

完整验证中的 EGL/DRI 权限日志来自无 `/dev/dri` 访问权限的容器环境；相关 noop 测试和全部 `wgpu-validation` 用例均通过。

## 性能复现

```bash
RUSTUP_HOME=/home/dev/.rustup CARGO_HOME=/home/dev/.cargo \
PATH=/home/dev/.cargo/bin:$PATH \
cargo run -p wgpu --example buffer_map_state_perf --release
```

该示例输出每个周期的纳秒数和组件/旧实现比值。热路径优化后的一次安静 release 采样中，0、1、8、64 个常驻读视图场景的比值分别约为 `1.0496`、`1.0332`、`1.0212`、`1.0425`。共享开发机上同时运行多个评测/构建任务时，微基准会有调度噪声；示例使用多组交替配对采样输出中位数和最佳配对比值。
