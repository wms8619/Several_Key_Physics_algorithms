import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class HeatEquation2D:
    """
    Solves the 2D heat equation: ∂u/∂t = α(∂²u/∂x² + ∂²u/∂y²)
    using explicit finite difference method.
    """
    
    def __init__(self, nx=50, ny=50, alpha=0.01, dx=0.1, dy=0.1, dt=0.001):
        self.nx, self.ny = nx, ny
        self.alpha = alpha  # Thermal diffusivity
        self.dx, self.dy = dx, dy
        self.dt = dt
        
        # Stability condition for explicit method
        self.cfl_x = alpha * dt / dx**2
        self.cfl_y = alpha * dt / dy**2
        
        if self.cfl_x + self.cfl_y > 0.5:
            print(f"Warning: CFL condition violated. Reduce dt for stability.")
        
        # Initialize temperature field
        self.u = np.zeros((ny, nx))
        self.u_prev = np.zeros((ny, nx))
        
        # Create coordinate arrays
        self.x = np.linspace(0, nx*dx, nx)
        self.y = np.linspace(0, ny*dy, ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        
    def set_initial_condition(self, condition_type="gaussian"):
        """Set initial temperature distribution."""
        if condition_type == "gaussian":
            # Gaussian heat source in center
            center_x, center_y = self.nx//2, self.ny//2
            sigma = min(self.nx, self.ny) / 8
            for i in range(self.ny):
                for j in range(self.nx):
                    r = np.sqrt((i-center_y)**2 + (j-center_x)**2)
                    self.u[i, j] = np.exp(-r**2 / (2*sigma**2))
        
        elif condition_type == "hot_spots":
            # Multiple hot spots
            centers = [(self.nx//4, self.ny//4), 
                        (3*self.nx//4, 3*self.ny//4),
                        (self.nx//2, self.ny//2)]
            for center_x, center_y in centers:
                for i in range(self.ny):
                    for j in range(self.nx):
                        r = np.sqrt((i-center_y)**2 + (j-center_x)**2)
                        if r < 5:
                            self.u[i, j] += np.exp(-r**2 / 8)
    
    def set_boundary_conditions(self, bc_type="fixed"):
        """Set boundary conditions."""
        self.bc_type = bc_type
        
    def apply_boundary_conditions(self):
        """Apply boundary conditions."""
        if self.bc_type == "fixed":
            # Fixed temperature at boundaries (Dirichlet)
            self.u[0, :] = 0   # Bottom
            self.u[-1, :] = 0  # Top
            self.u[:, 0] = 0   # Left
            self.u[:, -1] = 0  # Right
        
        elif self.bc_type == "insulated":
            # Insulated boundaries (Neumann - zero gradient)
            self.u[0, :] = self.u[1, :]      # Bottom
            self.u[-1, :] = self.u[-2, :]    # Top
            self.u[:, 0] = self.u[:, 1]      # Left
            self.u[:, -1] = self.u[:, -2]  # Right
    
    def solve_step(self):
        """Perform one time step using explicit finite differences."""
        self.u_prev[:, :] = self.u[:, :]
        
        # Interior points
        for i in range(1, self.ny-1):
            for j in range(1, self.nx-1):
                laplacian = (
                    (self.u_prev[i+1, j] - 2*self.u_prev[i, j] + self.u_prev[i-1, j]) / self.dx**2 +
                    (self.u_prev[i, j+1] - 2*self.u_prev[i, j] + self.u_prev[i, j-1]) / self.dy**2
                )
                self.u[i, j] = self.u_prev[i, j] + self.alpha * self.dt * laplacian
        
        self.apply_boundary_conditions()
    
    def solve(self, n_steps, save_interval=10):
        """Solve the heat equation for specified number of steps."""
        history = [self.u.copy()]
        
        for step in range(n_steps):
            self.solve_step()
            
            if step % save_interval == 0:
                history.append(self.u.copy())
        
        return history
    
    def get_total_energy(self):
        """Calculate total thermal energy (integral of temperature)."""
        return np.sum(self.u) * self.dx * self.dy
    
    def get_max_temperature(self):
        """Get maximum temperature."""
        return np.max(self.u)

# Demonstration
heat = HeatEquation2D(nx=50, ny=50, alpha=0.01, dx=0.1, dy=0.1, dt=0.001)
heat.set_initial_condition("gaussian")
heat.set_boundary_conditions("fixed")

# Solve for 1000 steps
history = heat.solve(1000, save_interval=50)

# Create visualization
fig = plt.figure(figsize=(12, 10))

# Plot initial condition
ax1 = plt.subplot(2, 2, 1)
im1 = ax1.imshow(history[0], extent=[0, 5, 0, 5], origin='lower', cmap='hot')
ax1.set_title('Initial Temperature Distribution')
plt.colorbar(im1, ax=ax1)

# Plot final state
ax2 = plt.subplot(2, 2, 2)
im2 = ax2.imshow(history[-1], extent=[0, 5, 0, 5], origin='lower', cmap='hot')
ax2.set_title('Final Temperature Distribution')
plt.colorbar(im2, ax=ax2)

# Plot energy evolution
ax3 = plt.subplot(2, 2, 3)
energies = []
for i, snapshot in enumerate(history):
    energy = np.sum(snapshot) * 0.1 * 0.1
    energies.append(energy)
ax3.plot(energies)
ax3.set_xlabel('Time step')
ax3.set_ylabel('Total Energy')
ax3.set_title('Energy Dissipation')
ax3.grid(True, alpha=0.3)

# Plot center temperature decay
ax4 = plt.subplot(2, 2, 4)
center_temps = []
center_x, center_y = 25, 25
for snapshot in history:
    center_temps.append(snapshot[center_y, center_x])
ax4.plot(center_temps)
ax4.set_xlabel('Time step')
ax4.set_ylabel('Center Temperature')
ax4.set_title('Temperature at Center')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Initial maximum temperature: {np.max(history[0]):.3f}")
print(f"Final maximum temperature: {np.max(history[-1]):.3f}")
print(f"Energy loss: {energies[0] - energies[-1]:.3f}")