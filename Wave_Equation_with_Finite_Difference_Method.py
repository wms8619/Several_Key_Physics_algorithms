import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class WaveEquation1D:
    """
    Solves the 1D wave equation: ∂²u/∂t² = c² ∂²u/∂x²
    using finite difference method with various boundary conditions.
    """
    
    def __init__(self, length=1.0, nx=100, c=1.0, dt=None):
        self.length = length
        self.nx = nx
        self.dx = length / (nx - 1)
        self.c = c  # Wave speed
        
        # Set time step based on CFL condition
        if dt is None:
            self.dt = self.dx / c * 0.9  # 90% of CFL limit for stability
        else:
            self.dt = dt
        
        # Check CFL condition
        cfl = c * self.dt / self.dx
        if cfl > 1.0:
            print(f"Warning: CFL condition violated (CFL = {cfl:.3f})")
        
        # Initialize wave fields
        self.u = np.zeros(nx)      # Current time step
        self.u_prev = np.zeros(nx)  # Previous time step
        self.u_next = np.zeros(nx)    # Next time step
        
        # Coordinate array
        self.x = np.linspace(0, length, nx)
        
        # Boundary condition type
        self.bc_type = "fixed"
    
    def set_initial_condition(self, condition_type="gaussian"):
        """Set initial displacement and velocity conditions."""
        if condition_type == "gaussian":
            # Gaussian pulse
            x0 = self.length / 2
            sigma = self.length / 20
            self.u = np.exp(-(self.x - x0)**2 / (2 * sigma**2))
            self.u_prev = self.u.copy()  # Zero initial velocity
        
        elif condition_type == "pluck":
            # Plucked string (triangular shape)
            x0 = self.length / 3
            for i in range(self.nx):
                if self.x[i] <= x0:
                    self.u[i] = self.x[i] / x0
                elif self.x[i] <= 2 * x0:
                    self.u[i] = (2 * x0 - self.x[i]) / x0
                else:
                    self.u[i] = 0
            self.u_prev = self.u.copy()
        
        elif condition_type == "sine":
            # Sine wave
            self.u = np.sin(2 * np.pi * self.x / self.length)
            self.u_prev = self.u.copy()
    
    def set_boundary_conditions(self, bc_type="fixed"):
        """Set boundary condition type."""
        self.bc_type = bc_type
    
    def apply_boundary_conditions(self):
        """Apply boundary conditions."""
        if self.bc_type == "fixed":
            # Fixed ends (Dirichlet)
            self.u[0] = 0
            self.u[-1] = 0
        
        elif self.bc_type == "free":
            # Free ends (Neumann - zero slope)
            self.u[0] = self.u[1]
            self.u[-1] = self.u[-2]
        
        elif self.bc_type == "periodic":
            # Periodic boundary conditions
            self.u[0] = self.u[-2]
            self.u[-1] = self.u[1]
    
    def solve_step(self):
        """Perform one time step using finite differences."""
        # Interior points using wave equation
        # u[i, n+1] = 2*u[i,n] - u[i,n-1] + (c*dt/dx)² * (u[i+1,n] - 2*u[i,n] + u[i-1,n])
        
        cfl_squared = (self.c * self.dt / self.dx)**2
        
        for i in range(1, self.nx - 1):
            self.u_next[i] = (2 * self.u[i] - self.u_prev[i] + 
                            cfl_squared * (self.u[i+1] - 2*self.u[i] + self.u[i-1]))
        
        # Update time levels
        self.u_prev[:] = self.u[:]
        self.u[:] = self.u_next[:]
        
        self.apply_boundary_conditions()
    
    def solve(self, n_steps, save_interval=10):
        """Solve the wave equation for specified number of steps."""
        history = [self.u.copy()]
        
        for step in range(n_steps):
            self.solve_step()
            
            if step % save_interval == 0:
                history.append(self.u.copy())
        
        return history
    
    def get_energy(self):
        """Calculate total energy (kinetic + potential)."""
        # Kinetic energy: KE = 0.5 * ∫(∂u/∂t)² dx
        # Approximate time derivative: v ≈ (u - u_prev) / dt
        velocity = (self.u - self.u_prev) / self.dt
        ke = 0.5 * np.trapz(velocity**2, self.x)
        
        # Potential energy: PE = 0.5 * c² * ∫(∂u/∂x)² dx
        # Approximate spatial derivative using finite differences
        du_dx = np.gradient(self.u, self.dx)
        pe = 0.5 * self.c**2 * np.trapz(du_dx**2, self.x)
        
        return ke + pe, ke, pe
    
    def get_max_displacement(self):
        """Get maximum absolute displacement."""
        return np.max(np.abs(self.u))

# Demonstration of different initial conditions and boundary conditions
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Test different initial conditions
initial_conditions = ['gaussian', 'pluck', 'sine']
boundary_conditions = ['fixed', 'free', 'periodic']

for i, (ic, bc) in enumerate(zip(initial_conditions, boundary_conditions)):
    # Create wave equation instance
    wave = WaveEquation1D(length=2.0, nx=200, c=1.0)
    wave.set_initial_condition(ic)
    wave.set_boundary_conditions(bc)
    
    # Solve
    history = wave.solve(1000, save_interval=100)
    
    # Plot results
    ax = axes[0, i]
    ax.plot(wave.x, history[0], 'b-', label='Initial', linewidth=2)
    ax.plot(wave.x, history[-1], 'r-', label='Final', linewidth=2)
    ax.set_title(f'IC: {ic}, BC: {bc}')
    ax.set_xlabel('Position')
    ax.set_ylabel('Displacement')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot energy evolution
    ax_energy = axes[1, i]
    energies = []
    for j, snapshot in enumerate(history):
        wave.u = snapshot
        total_energy, ke, pe = wave.get_energy()
        energies.append(total_energy)
    
    ax_energy.plot(energies)
    ax_energy.set_xlabel('Time step')
    ax_energy.set_ylabel('Total Energy')
    ax_energy.set_title('Energy Conservation')
    ax_energy.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Create animation for the most interesting case
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

wave = WaveEquation1D(length=2.0, nx=200, c=1.0)
wave.set_initial_condition("pluck")
wave.set_boundary_conditions("fixed")

# Set up the plot
line, = ax1.plot([], [], 'b-', linewidth=2)
ax1.set_xlim(0, 2)
ax1.set_ylim(-1.2, 1.2)
ax1.set_xlabel('Position')
ax1.set_ylabel('Displacement')
ax1.set_title('Wave Equation Simulation - Plucked String')
ax1.grid(True, alpha=0.3)

# Energy plot
energy_line, = ax2.plot([], [], 'r-', linewidth=2)
ax2.set_xlim(0, 100)
ax2.set_ylim(0, 1)
ax2.set_xlabel('Time step')
ax2.set_ylabel('Total Energy')
ax2.set_title('Energy Conservation')
ax2.grid(True, alpha=0.3)

def animate(frame):
    wave.solve_step()
    
    line.set_data(wave.x, wave.u)
    
    # Update energy
    total_energy, ke, pe = wave.get_energy()
    energy_history = [total_energy] if not hasattr(animate, 'energy_hist') else animate.energy_hist
    energy_history.append(total_energy)
    animate.energy_hist = energy_history[-100:]  # Keep last 100
    
    energy_line.set_data(range(len(animate.energy_hist)), animate.energy_hist)
    
    return line, energy_line

# Create animation
anim = FuncAnimation(fig, animate, frames=500, interval=50, blit=True)
plt.show()

print(f"Wave speed: {wave.c}")
print(f"Grid spacing: {wave.dx}")
print(f"Time step: {wave.dt}")
print(f"CFL number: {wave.c * wave.dt / wave.dx:.3f}")