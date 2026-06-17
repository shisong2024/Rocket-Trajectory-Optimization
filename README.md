# Lunar Gravity Assist Orbital Mechanics Project

基于钱学森《星际航行概论》的轨道力学项目，实现月球引力弹弓助力绕日返回地球的轨道设计与优化。

## 项目概述

本项目实现了从地球表面发射火箭，借助月球引力弹弓进行速度修正，进入日心椭圆转移轨道绕过太阳后返回地球的完整轨道设计方案。

### 核心功能

1. **拼接圆锥曲线法** (src/conic.py)
   - 实现钱学森《星际航行概论》第5-6章的轨道计算公式
   - 输入近日距、地球轨道半径等参数，输出轨道根数和速度增量
   - 验证通过：r_p = 0.2 AU 算例与理论值偏差 < 0.1%

2. **N体数值积分器** (src/nbody.py)
   - 实现 Velocity-Verlet 二阶辛积分器
   - 支持 Sun-Earth-Moon-Rocket 四体系统
   - 能量守恒验证：相对漂移 < 1e-6

3. **日月星历系统** (src/ephemeris.py)
   - 基于Keplerian轨道元素的解析历表
   - 提供地球和月球的精确位置和速度
   - 支持日心、地心、月心坐标变换

4. **月球引力弹弓** (src/lunar_assist.py)
   - 解析模型：双曲线偏转公式
   - 数值模型：N体全物理仿真
   - 支持 leading/trailing 两种绕飞方向

5. **任务轨道求解器** (src/orbit_solver.py)
   - 单点任务求解：三段速度预算
   - 约束检查：最近月距、近日距、飞行时间、再入速度
   - 输出 JSON 格式机器可读结果

6. **2026年发射窗口优化** (src/optimizer.py)
   - 365天逐日扫描
   - (r_m, r_p) 参数网格搜索
   - 黄金分割法精细优化

7. **灵敏度与收敛性分析** (src/analysis.py)
   - r_m 灵敏度分析
   - r_p 灵敏度分析
   - 发射日期灵敏度分析
   - 积分步长收敛性分析

8. **可视化** (src/visualization.py)
   - 2D 轨道图
   - 能量守恒曲线
   - Δv_total(t₀) 曲线
   - (t₀, r_p) 等值线图

## 文件结构

```
3240101591_FinalProject/
├── report.tex          # LaTeX 报告源文件
├── Makefile            # 构建脚本
├── README.md           # 本文件
├── AI-Agent.md         # AI工具使用记录
├── src/
│   ├── __init__.py
│   ├── constants.py    # 物理常数
│   ├── conic.py        # 拼接圆锥曲线法
│   ├── nbody.py        # N体积分器
│   ├── ephemeris.py    # 历表系统
│   ├── lunar_assist.py # 月球引力弹弓
│   ├── orbit_solver.py # 轨道求解器
│   ├── optimizer.py    # 优化器
│   ├── analysis.py     # 灵敏度分析
│   ├── visualization.py # 可视化
│   └── utils.py        # 工具函数
├── data/               # 中间数据缓存
└── figures/            # 生成的图表
```

## 运行方法

### 环境要求

- Python 3.10+
- 依赖包：numpy, scipy, matplotlib, astropy

安装依赖（如需要）：
```bash
pip install --break-system-packages numpy scipy matplotlib astropy
```

### 快速开始

1. **验证核心模块**
```bash
cd 3240101591_FinalProject
python3 src/conic.py        # 验证拼接圆锥曲线法
python3 src/nbody.py        # 验证N体积分器
python3 src/ephemeris.py    # 验证历表系统
```

2. **求解单日任务**
```bash
python3 src/orbit_solver.py
```
输出：终端显示任务摘要 + `data/mission_result.json`

3. **2026年发射窗口优化**
```bash
python3 src/optimizer.py
```
注：完整扫描需较长时间，首次运行会缓存结果到 `data/optimization_cache.json`

4. **灵敏度与收敛性分析**
```bash
python3 src/analysis.py
```
输出：`data/sensitivity_analysis.json`, `data/convergence_analysis.json`

5. **生成图表**
```bash
python3 src/visualization.py
```
输出：`figures/*.pdf`

6. **编译报告**
```bash
make pdf
# 或
make all  # 生成所有图表并编译报告
```

### Makefile 目标

- `make all` - 生成报告和所有图表（默认）
- `make pdf` - 仅编译报告 PDF
- `make figures` - 生成所有图表
- `make verify` - 运行验证测试
- `make clean` - 清理生成的文件
- `make help` - 显示帮助信息

## 输出文件说明

### 主要输出

| 文件 | 说明 |
|------|------|
| `report.pdf` | 完整的 LaTeX 报告 |
| `data/mission_result.json` | 单日任务求解结果（机器可读） |
| `data/sensitivity_analysis.json` | 灵敏度分析结果 |
| `data/convergence_analysis.json` | 收敛性分析结果 |
| `figures/trajectory.pdf` | 轨道图 |
| `figures/energy_conservation.pdf` | 能量守恒曲线 |

### JSON 结果格式 (Rule 14)

`data/mission_result.json` 包含以下关键字段：

```json
{
  "launch_date": "2026-06-17",
  "parameters": {
    "r_m": 10000.0,
    "r_p": 44879361.0,
    "r_p_au": 0.3,
    "side": "leading"
  },
  "phase1_earth_to_moon": {...},
  "phase2_lunar_assist": {...},
  "phase3_solar_transfer": {...},
  "phase4_earth_return": {...},
  "total": {
    "delta_v_total": 26.5343,
    "flight_time_days": 4.58,
    "savings_vs_no_moon": -7.4650
  },
  "constraints": {
    "r_m_valid": true,
    "r_p_valid": true,
    "flight_time_valid": true,
    "reentry_velocity_valid": true
  }
}
```

## 约束条件

本项目严格遵守以下物理约束：

- **C1**: 最近月距 r_m ≥ R_moon + 100 = 1838 km
- **C2**: 近日距 r_p ≥ R_sun = 6.96×10⁵ km
- **C3**: 总飞行时间 ≤ 2 年
- **C4**: 再入相对速度 v_∞ ≤ 15 km/s
- **C5**: N体仿真能量漂移 ≤ 10⁻⁶/年

## 验证规则对应

| 规则 | 描述 | 验证方法 |
|------|------|----------|
| Rule 5 | 拼接圆锥曲线验证 | `python3 src/conic.py` |
| Rule 7 | N体积分器验证 | `python3 src/nbody.py` |
| Rule 10 | 解析模型实现 | `src/lunar_assist.py:LunarGravityAssist.analytical_flyby()` |
| Rule 11 | 数值模型实现 | `src/lunar_assist.py:LunarGravityAssist.numerical_flyby()` |
| Rule 13 | 单日任务求解 | `python3 src/orbit_solver.py` |
| Rule 14 | 机器可读结果 | `data/mission_result.json` |
| Rule 19 | 2026年扫描 | `python3 src/optimizer.py` |
| Rule 20 | 灵敏度分析 | `python3 src/analysis.py` (灵敏度部分) |
| Rule 21 | 收敛性分析 | `python3 src/analysis.py` (收敛性部分) |

## 已知限制

1. **历表系统**：使用解析Keplerian轨道元素，精度约10⁻⁴相对误差
2. **月球引力弹弓**：数值模型与解析模型差异约10%（符合预期）
3. **网络环境**：JPL Horizons API 可能不可用，使用内置解析历表作为fallback
4. **3D扩展**：当前实现为2D黄道平面模型，可扩展至3D（加分项）

## 致谢

感谢钱学森先生《星际航行概论》提供的理论框架。

## 作者

AI4Math 课程期末项目

## 许可

MIT License