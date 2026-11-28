import numpy as np

class Manipulator3DOF:
    """
    3-DOF Articulated Robotic Manipulator
    Implements Forward Kinematics (DH parameters), Geometric Jacobian,
    Singularity Analysis, and Quintic Polynomial Trajectory Generation.
    """
    def __init__(self, l1=1.0, l2=0.8, l3=0.5):
        # Link lengths
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        
    def dh_transform(self, a, alpha, d, theta):
        """
        Standard Denavit-Hartenberg (D-H) 4x4 Transformation Matrix
        """
        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        
        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [ 0,       sa,       ca,      d],
            [ 0,        0,        0,      1]
        ])

    def forward_kinematics(self, q):
        """
        Computes the Cartesian positions of each joint and the end-effector.
        q: [theta1, theta2, theta3] (in radians)
        Returns: list of (x, y, z) coordinates for base, joint1, joint2, and end-effector.
        """
        # DH parameters for planar 3R arm (a, alpha, d, theta)
        T01 = self.dh_transform(self.l1, 0, 0, q[0])
        T12 = self.dh_transform(self.l2, 0, 0, q[1])
        T23 = self.dh_transform(self.l3, 0, 0, q[2])
        
        T02 = np.dot(T01, T12)
        T03 = np.dot(T02, T23)
        
        p0 = np.array([0.0, 0.0, 0.0])
        p1 = T01[:3, 3]
        p2 = T02[:3, 3]
        p3 = T03[:3, 3]
        
        return [p0, p1, p2, p3], T03

    def compute_jacobian(self, q):
        """
        Computes the 2x3 geometric Jacobian relating joint velocities to end-effector Cartesian velocities (vx, vy).
        J(q) = [ -l1*s1 - l2*s12 - l3*s123,  -l2*s12 - l3*s123,  -l3*s123 ]
               [  l1*c1 + l2*c12 + l3*c123,   l2*c12 + l3*c123,   l3*c123 ]
        """
        q1, q2, q3 = q
        q12 = q1 + q2
        q123 = q1 + q2 + q3
        
        s1 = np.sin(q1)
        c1 = np.cos(q1)
        s12 = np.sin(q12)
        c12 = np.cos(q12)
        s123 = np.sin(q123)
        c123 = np.cos(q123)
        
        J = np.array([
            [-self.l1 * s1 - self.l2 * s12 - self.l3 * s123, -self.l2 * s12 - self.l3 * s123, -self.l3 * s123],
            [ self.l1 * c1 + self.l2 * c12 + self.l3 * c123,  self.l2 * c12 + self.l3 * c123,  self.l3 * c123]
        ])
        return J

    def check_singularity(self, q):
        """
        Evaluates the manipulability index and condition number of the Jacobian.
        Manipulability: w = sqrt(det(J * J^T))
        """
        J = self.compute_jacobian(q)
        JJt = np.dot(J, J.T)
        manipulability = np.sqrt(np.linalg.det(JJt))
        singular_values = np.linalg.svd(J, compute_uv=False)
        condition_number = singular_values[0] / (singular_values[-1] + 1e-9)
        
        is_singular = manipulability < 0.05
        return manipulability, condition_number, is_singular

    def quintic_polynomial_trajectory(self, q0, qf, v0=0.0, vf=0.0, a0=0.0, af=0.0, duration=3.0, dt=0.02):
        """
        Generates a 5th-order (Quintic) polynomial trajectory:
        s(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
        Guarantees continuous position, velocity, and zero jerk at start/end points.
        """
        t = np.arange(0, duration + dt, dt)
        T = duration
        
        # Solving linear system for quintic coefficients:
        # q(0)=q0, v(0)=v0, a(0)=a0
        # q(T)=qf, v(T)=vf, a(T)=af
        num_joints = len(q0)
        positions = np.zeros((len(t), num_joints))
        velocities = np.zeros((len(t), num_joints))
        accelerations = np.zeros((len(t), num_joints))
        
        for j in range(num_joints):
            c0 = q0[j]
            c1 = v0
            c2 = 0.5 * a0
            
            # Boundary conditions matrix for [c3, c4, c5]
            M = np.array([
                [    T**3,       T**4,       T**5],
                [3 * T**2,   4 * T**3,   5 * T**4],
                [   6 * T,  12 * T**2,  20 * T**3]
            ])
            b = np.array([
                qf[j] - (c0 + c1 * T + c2 * T**2),
                vf - (c1 + 2 * c2 * T),
                af - (2 * c2)
            ])
            c3, c4, c5 = np.linalg.solve(M, b)
            
            # Compute profiles over time
            positions[:, j] = c0 + c1 * t + c2 * (t**2) + c3 * (t**3) + c4 * (t**4) + c5 * (t**5)
            velocities[:, j] = c1 + 2 * c2 * t + 3 * c3 * (t**2) + 4 * c4 * (t**3) + 5 * c5 * (t**4)
            accelerations[:, j] = 2 * c2 + 6 * c3 * t + 12 * c4 * (t**2) + 20 * c5 * (t**3)
            
        return t, positions, velocities, accelerations
