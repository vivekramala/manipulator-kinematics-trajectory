# Robotic Manipulator Kinematic Modeling & Trajectory Generator

A modular Python framework for articulated robotic arms implementing **Forward Kinematics (Denavit-Hartenberg parameterization)**, **Geometric Jacobian formulation**, **Singularity detection**, and **Quintic Polynomial Trajectory Generation** ($C^2$ continuity with zero boundary jerk).

---

## Mathematical Formulation

### 1. Forward Kinematics (D-H Convention)
Each joint transform $T_i^{i-1}$ is computed via the Denavit-Hartenberg (D-H) $4 \times 4$ homogeneous transformation matrix:
$$T_i^{i-1} = \begin{bmatrix} \cos\theta_i & -\sin\theta_i \cos\alpha_i & \sin\theta_i \sin\alpha_i & a_i \cos\theta_i \\ \sin\theta_i & \cos\theta_i \cos\alpha_i & -\cos\theta_i \sin\alpha_i & a_i \sin\theta_i \\ 0 & \sin\alpha_i & \cos\alpha_i & d_i \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

For the 3-link planar manipulator ($l_1 = 1.0\text{m}, l_2 = 0.8\text{m}, l_3 = 0.5\text{m}$), the end-effector pose is:
$$T_0^3 = T_0^1 T_1^2 T_2^3$$

### 2. Geometric Jacobian & Singularity Analysis
The $2 \times 3$ geometric Jacobian maps joint rates $\dot{q} = [\dot{q}_1, \dot{q}_2, \dot{q}_3]^T$ to linear end-effector velocities $[\dot{x}, \dot{y}]^T$:
$$\dot{x} = J(q) \dot{q}$$
$$J(q) = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} - l_3 s_{123} & -l_2 s_{12} - l_3 s_{123} & -l_3 s_{123} \\ l_1 c_1 + l_2 c_{12} + l_3 c_{123} & l_2 c_{12} + l_3 c_{123} & l_3 c_{123} \end{bmatrix}$$

- **Manipulability Index:** $w = \sqrt{\det(J J^T)}$
- **Singularity:** Occurs when $w \to 0$ (e.g., fully extended arm at $q_2 = 0, q_3 = 0$), where the arm loses full Cartesian rank and joint velocities saturate.

### 3. Quintic Polynomial Trajectory Generation
To ensure zero jerk at motion boundaries and prevent actuator vibrations, trajectories are generated using 5th-order polynomials:
$$s(t) = a_0 + a_1 t + a_2 t^2 + a_3 t^3 + a_4 t^4 + a_5 t^5$$
Satisfying 6 boundary constraints:
$$s(0) = q_0, \quad \dot{s}(0) = 0, \quad \ddot{s}(0) = 0$$
$$s(T) = q_f, \quad \dot{s}(T) = 0, \quad \ddot{s}(T) = 0$$

---

## Verified Execution Results

- **Forward Kinematics:** At $q = [30^\circ, 45^\circ, -30^\circ]$, End-Effector Position = `(1.427 m, 1.626 m, 0.000 m)`.
- **Singularity Detection:** At fully extended arm $q = [0^\circ, 0^\circ, 0^\circ]$, Manipulability $w = 0.0000$ (Correctly flagged as singular).
- **Trajectory Continuity:** 151 time steps over 3.0s with initial and final velocities $\dot{q} = 0$ and boundary accelerations $\ddot{q} = 0$.

---

## Verification Plot

![Trajectory Verification Plot](trajectory_plots.png)

---

## How to Run

```bash
python main.py
```
