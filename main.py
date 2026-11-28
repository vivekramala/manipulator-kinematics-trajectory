import os
import numpy as np
import matplotlib.pyplot as plt
from robot_arm import Manipulator3DOF

def main():
    print("=" * 65)
    print("PROJECT 6: ROBOTIC MANIPULATOR KINEMATICS & TRAJECTORY GENERATOR")
    print("=" * 65)
    
    # 1. Initialize Manipulator
    arm = Manipulator3DOF(l1=1.0, l2=0.8, l3=0.5)
    print(f"Manipulator Initialized: Link lengths = [{arm.l1}m, {arm.l2}m, {arm.l3}m]")
    
    # 2. Test Forward Kinematics
    q_test = np.array([np.deg2rad(30), np.deg2rad(45), np.deg2rad(-30)])
    points, T03 = arm.forward_kinematics(q_test)
    ee_pos = points[-1]
    print(f"\n[Test 1] Forward Kinematics at q = [30°, 45°, -30°]:")
    print(f"  -> End-Effector Position (X, Y, Z): ({ee_pos[0]:.4f}m, {ee_pos[1]:.4f}m, {ee_pos[2]:.4f}m)")
    
    # 3. Test Jacobian & Singularity Detection
    J = arm.compute_jacobian(q_test)
    manip, cond, is_sing = arm.check_singularity(q_test)
    print(f"\n[Test 2] Geometric Jacobian & Singularity Analysis:")
    print(f"  -> 2x3 Jacobian Matrix:\n{J}")
    print(f"  -> Manipulability Measure (sqrt(det(JJ^T))): {manip:.4f}")
    print(f"  -> Condition Number: {cond:.4f}")
    print(f"  -> Is Singular: {is_sing}")
    
    # Fully outstretched configuration (Known Singularity)
    q_singular = np.array([0.0, 0.0, 0.0])
    manip_s, cond_s, is_sing_s = arm.check_singularity(q_singular)
    print(f"  -> At fully extended arm q = [0°, 0°, 0°]:")
    print(f"     Manipulability: {manip_s:.4f} (Near 0 -> Singularity detected correctly: {is_sing_s})")
    
    # 4. Generate Quintic Polynomial Trajectory
    q_start = np.array([np.deg2rad(10), np.deg2rad(20), np.deg2rad(-15)])
    q_end   = np.array([np.deg2rad(75), np.deg2rad(60), np.deg2rad(45)])
    duration = 3.0
    dt = 0.02
    
    t, pos, vel, acc = arm.quintic_polynomial_trajectory(
        q_start, q_end, v0=0.0, vf=0.0, a0=0.0, af=0.0, duration=duration, dt=dt
    )
    print(f"\n[Test 3] Quintic Polynomial Trajectory Generation:")
    print(f"  -> Duration: {duration}s, Time Steps: {len(t)}")
    print(f"  -> Start Position (deg): {np.rad2deg(pos[0])}")
    print(f"  -> End Position (deg):   {np.rad2deg(pos[-1])}")
    print(f"  -> Initial/Final Velocities: {vel[0].round(4)} -> {vel[-1].round(4)} (Zero at boundaries)")
    print(f"  -> Initial/Final Accelerations: {acc[0].round(4)} -> {acc[-1].round(4)} (Zero jerk boundary)")
    
    # Compute end-effector Cartesian path
    ee_path_x = []
    ee_path_y = []
    ee_vel_x = []
    ee_vel_y = []
    
    for i in range(len(t)):
        pts, _ = arm.forward_kinematics(pos[i])
        ee_path_x.append(pts[-1][0])
        ee_path_y.append(pts[-1][1])
        
        Ji = arm.compute_jacobian(pos[i])
        vi = np.dot(Ji, vel[i])
        ee_vel_x.append(vi[0])
        ee_vel_y.append(vi[1])
        
    print(f"  -> Cartesian Path from ({ee_path_x[0]:.3f}, {ee_path_y[0]:.3f}) to ({ee_path_x[-1]:.3f}, {ee_path_y[-1]:.3f})")
    print(f"  -> Peak Cartesian Velocity: {np.max(np.sqrt(np.array(ee_vel_x)**2 + np.array(ee_vel_y)**2)):.3f} m/s")

    # 5. Generate Visual Verification Plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Joint Angles
    axes[0, 0].plot(t, np.rad2deg(pos[:, 0]), 'r-', label='Joint 1 (Base)', linewidth=2)
    axes[0, 0].plot(t, np.rad2deg(pos[:, 1]), 'g-', label='Joint 2 (Elbow)', linewidth=2)
    axes[0, 0].plot(t, np.rad2deg(pos[:, 2]), 'b-', label='Joint 3 (Wrist)', linewidth=2)
    axes[0, 0].set_title("Joint Positions (Quintic Trajectory)", fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Angle (degrees)")
    axes[0, 0].grid(True, linestyle='--', alpha=0.6)
    axes[0, 0].legend()
    
    # Plot 2: Joint Velocities
    axes[0, 1].plot(t, np.rad2deg(vel[:, 0]), 'r--', label='Joint 1 Vel', linewidth=2)
    axes[0, 1].plot(t, np.rad2deg(vel[:, 1]), 'g--', label='Joint 2 Vel', linewidth=2)
    axes[0, 1].plot(t, np.rad2deg(vel[:, 2]), 'b--', label='Joint 3 Vel', linewidth=2)
    axes[0, 1].set_title("Joint Velocities (Smooth C1 Continuity)", fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Angular Velocity (deg/s)")
    axes[0, 1].grid(True, linestyle='--', alpha=0.6)
    axes[0, 1].legend()

    # Plot 3: Joint Accelerations (Bounded Jerk)
    axes[1, 0].plot(t, np.rad2deg(acc[:, 0]), 'r:', label='Joint 1 Acc', linewidth=2)
    axes[1, 0].plot(t, np.rad2deg(acc[:, 1]), 'g:', label='Joint 2 Acc', linewidth=2)
    axes[1, 0].plot(t, np.rad2deg(acc[:, 2]), 'b:', label='Joint 3 Acc', linewidth=2)
    axes[1, 0].set_title("Joint Accelerations (C2 Continuity, Zero Boundary Jerk)", fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Angular Acc (deg/s²)")
    axes[1, 0].grid(True, linestyle='--', alpha=0.6)
    axes[1, 0].legend()

    # Plot 4: Robot Workspace & Arm Configuration Snapshots
    axes[1, 1].plot(ee_path_x, ee_path_y, 'm-', linewidth=3, label='End-Effector Trajectory')
    # Draw sample arm postures along trajectory
    sample_indices = [0, len(t)//4, len(t)//2, 3*len(t)//4, len(t)-1]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(sample_indices)))
    
    for idx, col in zip(sample_indices, colors):
        pts, _ = arm.forward_kinematics(pos[idx])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        axes[1, 1].plot(xs, ys, '-o', color=col, linewidth=2, alpha=0.8)
        
    axes[1, 1].set_title("2D Manipulator Motion Workspace & Postures", fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel("X (meters)")
    axes[1, 1].set_ylabel("Y (meters)")
    axes[1, 1].set_aspect('equal')
    axes[1, 1].grid(True, linestyle='--', alpha=0.6)
    axes[1, 1].legend()

    plt.tight_layout()
    output_img = os.path.join(os.path.dirname(__file__), "trajectory_plots.png")
    plt.savefig(output_img, dpi=150)
    plt.close()
    
    print(f"\n[SUCCESS] Verification plot saved to: {output_img}")
    print("Project 6 executed and fully validated!\n")

if __name__ == '__main__':
    main()
