import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Particle:
    """Represents a particle in 2D space with position, velocity, and mass."""
    def __init__(self, x, y, vx, vy, mass=1.0):
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.array([vx, vy], dtype=float)
        self.acc = np.zeros(2)
        self.mass = mass
        
    def apply_force(self, force):
        """Apply a force to the particle (F = ma)."""
        self.acc += force / self.mass

class MolecularDynamics:
    """2D Molecular Dynamics simulation using Velocity Verlet integration."""
    
    def __init__(self, n_particles=50, box_size=10.0, dt=0.01):
        self.n_particles = n_particles
        self.box_size = box_size
        self.dt = dt
        self.particles = []
        self.epsilon = 1.0  # Lennard-Jones parameter
        self.sigma = 1.0    # Lennard-Jones parameter
        
        # Initialize particles with random positions and velocities
        np.random.seed(42)
        for i in range(n_particles):
            x = np.random.uniform(0, box_size)
            y = np.random.uniform(0, box_size)
            vx = np.random.normal(0, 0.1)
            vy = np.random.normal(0, 0.1)
            self.particles.append(Particle(x, y, vx, vy))
    
    def lennard_jones_potential(self, r):
        """Lennard-Jones potential: V(r) = 4ε[(σ/r)^12 - (σ/r)^6]."""
        if r < 2.5 * self.sigma:
            sr = self.sigma / r
            sr6 = sr**6
            return 4 * self.epsilon * (sr6**2 - sr6)
        return 0.0
    
    def lennard_jones_force(self, r):
        """Force from Lennard-Jones potential: F = -dV/dr."""
        if r < 2.5 * self.sigma:
            sr = self.sigma / r
            sr6 = sr**6
            return 24 * self.epsilon * (2 * sr6**2 - sr6) / r
        return 0.0
    
    def compute_forces(self):
        """Compute forces between all particle pairs."""
        # Reset accelerations
        for particle in self.particles:
            particle.acc = np.zeros(2)
        
        # Compute pairwise forces
        for i in range(self.n_particles):
            for j in range(i + 1, self.n_particles):
                p1, p2 = self.particles[i], self.particles[j]
                
                # Minimum image convention for periodic boundary conditions
                dr = p2.pos - p1.pos
                dr = dr - self.box_size * np.round(dr / self.box_size)
                
                r = np.linalg.norm(dr)
                if r > 0:
                    force_magnitude = self.lennard_jones_force(r)
                    force_vector = force_magnitude * dr / r
                    
                    p1.apply_force(-force_vector)
                    p2.apply_force(force_vector)
    
    def velocity_verlet_step(self):
        """Perform one Velocity Verlet integration step."""
        # First half of velocity update
        for particle in self.particles:
            particle.vel += 0.5 * particle.acc * self.dt
            particle.pos += particle.vel * self.dt
        
        # Apply periodic boundary conditions
        for particle in self.particles:
            particle.pos = np.mod(particle.pos, self.box_size)
        
        # Compute new forces
        self.compute_forces()
        
        # Second half of velocity update
        for particle in self.particles:
            particle.vel += 0.5 * particle.acc * self.dt
    
    def get_temperature(self):
        """Calculate instantaneous temperature from kinetic energy."""
        kinetic_energy = 0.0
        for particle in self.particles:
            kinetic_energy += 0.5 * particle.mass * np.sum(particle.vel**2)
        return 2 * kinetic_energy / (2 * self.n_particles)
    
    def animate(self, n_steps=1000, save_interval=10):
        """Run simulation and collect data for animation."""
        positions_history = []
        
        for step in range(n_steps):
            self.velocity_verlet_step()
            
            if step % save_interval == 0:
                positions = np.array([p.pos for p in self.particles])
                positions_history.append(positions.copy())
        
        return positions_history

# Run the simulation
md = MolecularDynamics(n_particles=25, box_size=10.0, dt=0.01)
positions_history = md.animate(n_steps=2000, save_interval=20)

# Visualize results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot trajectory
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 10)
ax1.set_aspect('equal')
ax1.set_title('Molecular Dynamics Simulation')

# Plot initial and final configurations
initial_pos = positions_history[0]
final_pos = positions_history[-1]

ax1.scatter(initial_pos[:, 0], initial_pos[:, 1], 
           c='blue', alpha=0.6, s=100, label='Initial')
ax1.scatter(final_pos[:, 0], final_pos[:, 1], 
           c='red', alpha=0.6, s=100, label='Final')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot temperature evolution
temperatures = []
md_temp = MolecularDynamics(n_particles=25, box_size=10.0, dt=0.01)
for step in range(1000):
    md_temp.velocity_verlet_step()
    if step % 10 == 0:
        temperatures.append(md_temp.get_temperature())

ax2.plot(temperatures)
ax2.set_xlabel('Time step')
ax2.set_ylabel('Temperature')
ax2.set_title('Temperature Evolution')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Final temperature: {temperatures[-1]:.2f}")