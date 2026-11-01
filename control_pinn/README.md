# Linear magnetic diffusion: IPOPT benchmark

This package solves a finite-horizon optimal-control problem for **linear**
magnetic diffusion. It uses P1 finite elements in space, implicit Euler in time,
and IPOPT through CasADi. Permeability and conductivity are constant.

The IPOPT output is an **open-loop optimal trajectory for the selected initial
condition**, suitable as a deterministic cost reference. The actor evaluator
separately evaluates a learned feedback policy on the same discrete plant.

## Run the benchmark

Python 3.10 or newer:

    python -m pip install -r requirements.txt
    python magnetic_diffusion_ipopt.py --config config_linear.json --check-riccati --check-refinement

The default run has 40 elements, 39 internal potential coefficients, one actuator,
and 800 control intervals. A time feature brings the actor input dimension to 40.
The output folder is results_magnetic_linear.

For a quick smoke run:

    python magnetic_diffusion_ipopt.py --n-elements 12 --T 0.2 --dt 0.02 --no-plots --out smoke

The smoke grid is intentionally coarse. Use refinement checks for a numerical
reference.

## Physical model and units

We use a one-dimensional conducting slab, invariant along y and z:

    A(x,t) = (0, 0, a(x,t))
    B(x,t) = (0, -da/dx, 0)
    sigma * da/dt - (1/mu) * d2a/dx2 = J_source(x,t)
    a(0,t) = a(length,t) = 0
    mu = MU_0 * relative_permeability
    J_source = current_density_scale * (sum_j b_j(x)*u_j(t) + f(x,t))

This is the magnetoquasistatic model for a stationary conductor. The two fixed
potential boundaries are part of this benchmark; they are not magnetic-field
Dirichlet boundaries. In particular, they constrain the spatial integral of By.
The illustrative defaults are not a calibrated material/device model.

The finite-element state is dimensionless:

    a(x,t) = potential_scale * sum_i z_i(t) * phi_i(x)

The potential is continuous and piecewise linear. By is piecewise constant and
is computed exactly from its derivative on each element. The mass and stiffness
matrices are assembled from the P1 basis; source loads use two-point Gauss
quadrature.

## Change the problem

Edit **config_linear.json**. Alternatively edit ProblemConfig at the top of
magnetic_diffusion_ipopt.py and run without --config.

| Parameter | Meaning |
| --- | --- |
| length | Slab thickness/interval length, m |
| n_elements | Number of spatial elements; internal PDE state dimension is n_elements - 1 |
| relative_permeability | Constant relative permeability, dimensionless |
| conductivity | Electrical conductivity, S/m |
| potential_scale | Vector-potential normalization, T m |
| magnetic_field_scale | Magnetic-flux-density normalization, T |
| current_density_scale | Current-density normalization, A/m² |
| T, dt | Horizon and control interval in seconds; T/dt must be an integer |
| gamma | Discount per control interval |
| q_field | Weight on the spatial mean of (By / magnetic_field_scale)² |
| q_potential | Optional weight on the spatial mean of (a / potential_scale)² |
| r | Positive weight on sum_j u_j² |
| terminal_weight | Final state penalty in the integral-cost convention |
| action_limit | Symmetric limit on each normalized control; null removes bounds |
| actuator_centers | Gaussian actuator centers as fractions of length; one control per entry |
| actuator_width | Gaussian width as a fraction of length |
| initial_modes | Sine-series coefficients of the normalized initial potential |
| forcing_amplitude | Known imposed-current amplitude divided by current_density_scale |
| forcing_mode | Spatial sine mode of the imposed current |
| forcing_frequency | Temporal frequency of the imposed current, Hz |
| include_remaining_time | Append remaining_time/T to the actor observation |
| cost_convention | "sum" for the original reward convention; "integral" for the quadrature cost |
| seed | Reproducible random initial conditions for the training adapter |
| ipopt_tol, ipopt_max_iter, ipopt_print_level | IPOPT settings |

For other spatial shapes, edit only initial_profile, actuator_profiles, and
forcing_profile near the top of the main module. They receive physical positions
in meters. Profiles are independent of the mesh.

Examples:

    python magnetic_diffusion_ipopt.py --config config_linear.json --mu-r 200 --sigma 1e7
    python magnetic_diffusion_ipopt.py --config config_linear.json --gamma 0.99
    python magnetic_diffusion_ipopt.py --config config_linear.json --action-limit 0.2
    python magnetic_diffusion_ipopt.py --mode riccati --unbounded

Keep gamma equal to the value used during training for a direct comparison.
To change dt while preserving the same physical discount rate, use
gamma_new = gamma_old ** (dt_new / dt_old). The refinement checker does this.

## Cost convention

The running penalty is

    ell(z,u) = spatial_mean[q_potential*(a/potential_scale)^2
                           + q_field*(By/magnetic_field_scale)^2]
               + r * sum_j u_j^2

The spatial mean is an integral divided by length, NOT an unweighted sum over
nodes. Its FEM state matrix is

    Q = [q_potential*M + q_field*(potential_scale/magnetic_field_scale)^2*S] / length
    R = r*I

The canonical finite-horizon quadrature cost is

    J_integral = dt * sum(k=0..N-1) gamma^k * ell(z_k,u_k)
                 + gamma^N * terminal_weight * (z_N.T @ Q @ z_N)
    J_discrete = J_integral / dt

With cost_convention="sum", J and cost refer to J_discrete. With "integral",
they refer to J_integral. The minimizer is unchanged because these objectives
differ only by the constant factor dt. The legacy J_continuous and
J_continuous_approx keys both alias J_integral: they are quadrature
approximations, not an exact continuous-PDE cost.

Stage costs use z_k and u_k, matching the supplied Van der Pol/RL convention.
Dynamics use implicit Euler. On the last transition, the environment includes
the terminal penalty in reward with the discount factor needed to reproduce
gamma^N. With the default terminal_weight=0, reward is simply -ell in sum mode.

## Compatibility with the supplied code

The numerical solver returns the familiar dictionary keys:

    t, X, U, x, u, J, cost, J_discrete, J_continuous

X has shape (N+1, n_elements-1), and U has shape (N, number_of_actuators).
X contains normalized potential coefficients, not physical magnetic-field
samples. Full physical fields are returned separately.

MagneticDiffusionEnv preserves:

    state = env.resetar(x_0)
    next_state, reward = env.passo(action)

The English reset/step names work too. The observation contains all normalized
interior potential coefficients, followed by remaining_time/T when enabled.
The time feature lets a finite-horizon actor distinguish different remaining
horizons. The initial x_0 argument contains only the interior nodal coefficients.

Use env.state_dim and env.action_dim instead of the fixed dimensions 2 and 1
in the original Van der Pol script. Use env.done as the replay-buffer terminal
flag. env.resetar(randomize=True) samples reproducible initial sine coefficients.

Two optional adapters are included:

- train_magnetic_td3.py reuses the supplied TD3Agent and ReplayBuffer.
- eval_magnetic_diffusion.py reuses the supplied Ator class and the checkpoint
  keys "ator" / "ator_alvo".

The legacy directory contains unchanged copies of the uploaded
ddpg_fun(1).py and td3_fun(1).py, renamed to their import names. The new adapters
can instead use your matching local modules through --source-dir.

The old train_td3.py and eval_controler.py remain specific to Van der Pol.
Use the new adapters for the PDE. Existing two-state Van der Pol actor weights
must be retrained for the new state and action spaces.

PyTorch is required only for these optional adapters. Use your existing PyTorch
environment or install a build appropriate for your hardware.

    python train_magnetic_td3.py --config config_linear.json --episodes 100 --save td3_magnetic.pt
    python eval_magnetic_diffusion.py --config config_linear.json --checkpoint td3_magnetic.pt --compare-ipopt

The training adapter saves the physical/numerical configuration in checkpoint
metadata. The evaluator checks dimensions, action-bound buffers, and that
configuration. This example does not promise TD3 convergence in 100 episodes.

For an existing in-memory agent, no actor serialization is necessary:

    result = rollout_policy(config, lambda observation, t: agent.act(observation))

## Output files

| File | Contents |
| --- | --- |
| config.json | Complete resolved configuration |
| trajectory.csv | time,x1,...,xN,cost; last column is accumulated selected cost |
| controls.csv | Interval start time and each normalized control |
| solution.npz | Time, states, controls, spatial grids, physical potential/field, stage costs |
| summary.json | Both cost conventions, solver residuals, physical parameters, verification |
| solution.png | Physical magnetic field, potential profiles, controls, accumulated cost |

The CSV x-columns contain only potential coefficients; the actor's optional
time feature is reconstructed from time and T.

Read arrays with:

    data = np.load("results_magnetic_linear/solution.npz", allow_pickle=False)
    B = data["magnetic_field"]  # tesla, (N+1, n_elements)
    A = data["potential"]       # tesla meter, (N+1, n_elements+1)

The included example_results directory was generated with config_linear.json.

## Numerical verification

Run:

    python -m unittest -v

The tests include an independent finite-horizon Riccati/DP calculation with
discount, known time-dependent forcing, multiple actuators, and a terminal
penalty. They also verify active control bounds, environment rewards, FEM
physical costs, temporal convergence against a matrix exponential, and spatial
convergence against an analytic diffusion mode.

--check-riccati compares IPOPT and Riccati on the SAME unbounded problem.
If the configured problem has control bounds, this check solves a separate
unbounded verification problem; it does not compare different feasible sets
as if they were identical.

--check-refinement replays the SAME optimized controls with twice as many
elements and half the time step. It preserves the physical discount rate and
the original P1 initial function. It reports an integral-cost change, not a new
optimal cost. Repeat refinements to assess the desired PDE accuracy.

The linear model with positive r, nonnegative state weights and box control
bounds is a convex quadratic problem. Its solved discrete optimum is a useful
reference; PDE discretization error is assessed separately.

See VALIDATION.md for the checks actually run in the delivery environment.

## References

- CasADi optimal-control documentation: https://web.casadi.org/docs/#optimal-control-with-casadi
- IPOPT documentation: https://coin-or.github.io/Ipopt/
- Nicaise and Tröltzsch, "Optimal control of some quasilinear Maxwell equations
  of parabolic type" (2017): https://doi.org/10.3934/dcdss.2017073

