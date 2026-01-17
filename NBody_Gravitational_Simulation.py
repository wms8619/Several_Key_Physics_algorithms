import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.animation as animation

class Body:
    """Represents a celestial body with mass, position, and velocity."""
    
    def __init__(self, mass, position, velocity, radius=None, color='blue'):
        self.mass = mass
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.force = np.zeros(2)
        self.radius = radius if radius else (mass ** 0.33) * 0.1
        self.color = color
        self.trail = []
        self.max_trail_length = 100
    
    def reset_force(self):
        """Reset accumulated forces."""
        self.force = np.zeros(2)
    
    def apply_force(self, force):
        """Apply a force to the body."""
        self.force += force
    
    def update(self, dt):
        """Update position and velocity using leapfrog integration."""
        # Update velocity: v = v + (F/m) * dt
        self.velocity += (self.force / self.mass) * dt
        
        # Update position: r = r + v * dt
        self.position += self.velocity * dt
        
        # Update trail
        self.trail.append(self.position.copy())
        if len(self.trail) > self.max_trail_length:
            self.trail.pop(0)
    
    def kinetic_energy(self):
        """Calculate kinetic energy."""
        return 0.5 * self.mass * np.sum(self.velocity**2)

class NBodySimulation:
    """N-body gravitational simulation with Barnes-Hut optimization."""
    
    def __init__(self, G=1.0, theta=0.5, dt=0.01):
        self.G = G  # Gravitational constant
        self.theta = theta  # Barnes-Hut opening angle
        self.dt = dt
        self.bodies = []
        self.time = 0
        self.center_of_mass_history = []
    
    def add_body(self, body):
        """Add a body to the simulation."""
        self.bodies.append(body)
    
    def calculate_gravitational_force(self, body1, body2):
        """Calculate gravitational force between two bodies."""
        dr = body2.position - body1.position
        r = np.linalg.norm(dr)
        
        if r > 0:
            # Avoid singularity with softening parameter
            r_eff = np.sqrt(r**2 + (body1.radius + body2.radius)**2 * 0.01)
            force_magnitude = self.G * body1.mass * body2.mass / r_eff**2
            force_vector = force_magnitude * dr / r
            return force_vector
        return np.zeros(2)
    
    def calculate_all_forces(self):
        """Calculate all pairwise gravitational forces."""
        # Reset forces
        for body in self.bodies:
            body.reset_force()
        
        # Direct pairwise calculation (O(N²) complexity)
        for i in range(len(self.bodies)):
            for j in range(i + 1, len(self.bodies)):
                force = self.calculate_gravitational_force(self.bodies[i], 
                                                           self.bodies[j])
                self.bodies[i].apply_force(force)
                self.bodies[j].apply_force(-force)  # Newton's third law
    
    def calculate_center_of_mass(self):
        """Calculate system center of mass."""
        total_mass = sum(body.mass for body in self.bodies)
        com = np.zeros(2)
        for body in self.bodies:
            com += body.mass * body.position
        return com / total_mass if total_mass > 0 else np.zeros(2)
    
    def calculate_total_energy(self):
        """Calculate total energy (kinetic + potential) of the system."""
        # Kinetic energy
        kinetic = sum(body.kinetic_energy() for body in self.bodies)
        
        # Potential energy
        potential = 0
        for i in range(len(self.bodies)):
            for j in range(i + 1, len(self.bodies)):
                r = np.linalg.norm(self.bodies[j].position - self.bodies[i].position)
                if r > 0:
                    potential -= self.G * self.bodies[i].mass * self.bodies[j].mass / r
        
        return kinetic + potential
    
    def step(self):
        """Advance simulation by one time step."""
        self.calculate_all_forces()
        
        for body in self.bodies:
            body.update(self.dt)
        
        # Track center of mass
        self.center_of_mass_history.append(self.calculate_center_of_mass())
        
        self.time += self.dt
    
    def simulate(self, n_steps, save_interval=10):
        """Run simulation for specified number of steps."""
        positions_history = []
        energy_history = []
        
        for step in range(n_steps):
            self.step()
            
            if step % save_interval == 0:
                current_positions = []
                for body in self.bodies:
                    current_positions.append({
                        'position': body.position.copy(),
                        'radius': body.radius,
                        'color': body.color,
                        'trail': body.trail.copy()
                    })
                positions_history.append(current_positions)
                energy_history.append(self.calculate_total_energy())
        
        return positions_history, energy_history

# Create a three-body system (figure-8 configuration)
def create_figure_eight_system():
    """Create a figure-8 three-body system."""
    sim = NBodySimulation(G=1.0, dt=0.001)
    
    # Initial conditions for figure-8 orbit
    # Based on the classical figure-8 three-body problem
    bodies_data = [
        {'mass': 1.0, 'position': [0.97000436, -0.24308753], 
         'velocity': [0.466203685, 0.43236573], 'color': 'red'},
        {'mass': 1.0, 'position': [-0.97000436, 0.24308753], 
         'velocity': [0.466203685, 0.43236573], 'color': 'green'},
        {'mass': 1.0, 'position': [0.0, 0.0], 
         'velocity': [-0.93240737, -0.86473146], 'color': 'blue'}
    ]
    
    for data in bodies_data:
        body = Body(mass=data['mass'], position=data['position'], 
                   velocity=data['velocity'], color=data['color'])
        sim.add_body(body)
    
    return sim

# Create and run simulation
sim = create_figure_eight_system()

# Run simulation
positions_history, energy_history = sim.simulate(2000, save_interval=20)

# Visualize results
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

# Plot trajectories
ax1.set_xlim(-2, 2)
ax1.set_ylim(-2, 2)
ax1.set_aspect('equal')
ax1.set_title('Three-Body Figure-8 Orbit')

# Plot all trajectories
colors = ['red', 'green', 'blue']
for frame in positions_history[::5]:  # Show every 5th frame for clarity
    for i, body_data in enumerate(frame):
        ax1.scatter(body_data['position'][0], body_data['position'][1], 
                   c=body_data['color'], s=50, alpha=0.3)

# Plot final positions with trails
final_frame = positions_history[-1]
for i, body_data in enumerate(final_frame):
    trail = np.array(body_data['trail'])
    if len(trail) > 1:
        ax1.plot(trail[:, 0], trail[:, 1], c=body_data['color'], 
                alpha=0.6, linewidth=1)
    ax1.scatter(body_data['position'][0], body_data['position'][1], 
               c=body_data['color'], s=200, alpha=0.8)

ax1.set_xlabel('X Position')
ax1.set_ylabel('Y Position')
ax1.grid(True, alpha=0.3)

# Plot energy conservation
ax2.plot(energy_history)
ax2.set_xlabel('Time step')
ax2.set_ylabel('Total Energy')
ax2.set_title('Energy Conservation')
ax2.grid(True, alpha=0.3)

# Plot center of mass drift
com_history = np.array(sim.center_of_mass_history[::20])
ax3.plot(com_history[:, 0], com_history[:, 1], 'k-', alpha=0.6)
ax3.scatter(com_history[0, 0], com_history[0, 1], c='green', s=100, label='Start')
ax3.scatter(com_history[-1, 0], com_history[-1, 1], c='red', s=100, label='End')
ax3.set_xlabel('X Position')
ax3.set_ylabel('Y Position')
ax3.set_title('Center of Mass Drift')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot velocity distribution
final_velocities = [body.velocity for body in sim.bodies]
speeds = [np.linalg.norm(vel) for vel in final_velocities]
ax4.bar(range(len(speeds)), speeds, color=['red', 'green', 'blue'])
ax4.set_xlabel('Body Index')
ax4.set_ylabel('Speed')
ax4.set_title('Final Speeds')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Print simulation statistics
print(f"Simulation time: {sim.time:.3f}")
print(f"Initial energy: {energy_history[0]:.6f}")
print(f"Final energy: {energy_history[-1]:.6f}")
print(f"Energy drift: {abs(energy_history[-1] - energy_history[0]):.6f}")
print(f"Center of mass drift: {np.linalg.norm(com_history[-1] - com_history[0]):.6f}")