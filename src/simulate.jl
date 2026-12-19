struct SimulationSolution{TT,CT,IT}
    trajectory::TT  # trajectory pieces for each control cycle
    controls::CT  # control inputs for each control cycle
    disturbances::IT  # disturbances for each control cycle
end

Base.length(sol::SimulationSolution) = length(sol.trajectory)
function Base.getindex(sol::SimulationSolution, i)
    return SimulationSolution(sol.trajectory[i],
                              sol.controls[i],
                              sol.disturbances[i])
end
trajectory(sol::SimulationSolution) = sol.trajectory
controls(sol::SimulationSolution) = sol.controls
disturbances(sol::SimulationSolution) = sol.disturbances

struct EnsembleSimulationSolution{TT,CT,IT}
    solutions::Vector{SimulationSolution{TT,CT,IT}}
end

# constructor from a bulk input
function EnsembleSimulationSolution(simulations, controls, disturbances)
    n = length(simulations)  # number of pieces
    m = length(simulations[1].u)  # number of trajectories
    @assert n == length(controls) == length(disturbances) "incompatible lengths"
    @assert all(m == length(piece.u) for piece in simulations)

    simulations_new = @inbounds [[simulations[i].u[j] for i in 1:n] for j in 1:m]
    controls_new = @inbounds [[controls[i][j] for i in 1:n] for j in 1:m]
    disturbances_new = @inbounds [[(isassigned(disturbances, i) ? disturbances[i][j] : nothing)
                                   for i in 1:n] for j in 1:m]
    solutions = @inbounds [SimulationSolution(simulations_new[j],
                                              controls_new[j], disturbances_new[j]) for j in 1:m]
    return EnsembleSimulationSolution(solutions)
end

Base.length(ess::EnsembleSimulationSolution) = length(ess.solutions)
Base.getindex(ess::EnsembleSimulationSolution, i) = ess.solutions[i]
function solutions(ess::EnsembleSimulationSolution, i)
    return EnsembleSimulationSolution([sol[i] for sol in ess.solutions])
end
trajectory(ess::EnsembleSimulationSolution, i) = trajectory(ess[i])
trajectories(ess::EnsembleSimulationSolution) = trajectory.(ess.solutions)
controls(ess::EnsembleSimulationSolution, i) = controls(ess[i])
controls(ess::EnsembleSimulationSolution) = controls.(ess.solutions)
disturbances(ess::EnsembleSimulationSolution, i) = disturbances(ess[i])
disturbances(ess::EnsembleSimulationSolution) = disturbances.(ess.solutions)

"""
    simulate(cp::AbstractControlProblem, args...; kwargs...)

Simulate a controlled system for a family of random trajectories.

### Input

- `cp`           -- controlled problem
- `trajectories` -- (optional, default: `10`) number of simulated trajectories

### Output

An object of type `EnsembleSimulationSolution`.

### Notes

This function uses the ensemble simulations feature from
[`OrdinaryDiffEq.jl`](https://github.com/SciML/OrdinaryDiffEq.jl).
"""
function simulate(cp::AbstractControlProblem, args...; kwargs...)
    ivp = plant(cp)
    network = controller(cp)
    st_vars = states(cp)
    dist_vars = disturbances(cp)
    X₀ = project(initial_state(cp), st_vars)
    use_disturbance = !isempty(dist_vars)
    if use_disturbance
        W₀ = project(initial_state(cp), dist_vars)
    end
    τ = period(cp)
    time_span = _get_tspan(args...; kwargs...)
    trajectories = get(kwargs, :trajectories, 10)
    inplace = get(kwargs, :inplace, true)
    preprocessing = control_preprocessing(cp)
    postprocessing = control_postprocessing(cp)
    include_vertices = get(kwargs, :include_vertices, false)

    t = tstart(time_span)
    iterations = ceil(Int, diam(time_span) / τ)

    # sample initial states
    x0_vec = sample(X₀, trajectories; include_vertices=include_vertices)
    trajectories = length(x0_vec)

    # preallocate
    extended = Vector{Vector{Float64}}(undef, trajectories)
    simulations = _initialize_simulation_container(iterations)
    @assert !isnothing(simulations)
    all_controls = Vector{Vector{Vector{Float64}}}(undef, iterations)
    all_disturbances = Vector{Vector{Vector{Float64}}}(undef, iterations)

    @inbounds for i in 1:iterations
        # compute control inputs
        control_signals = Vector{Vector{Float64}}(undef, trajectories)
        for j in 1:trajectories
            x₀ = x0_vec[j]
            x₀ = apply(preprocessing, x₀)
            network_output = forward(x₀, network)
            control_signals[j] = apply(postprocessing, network_output)
        end
        all_controls[i] = control_signals

        # compute disturbances
        if use_disturbance
            @assert @isdefined W₀
            disturbance_signals = sample(W₀, trajectories)
            all_disturbances[i] = disturbance_signals
        end

        # extend system state with disturbances
        for j in 1:trajectories
            if use_disturbance
                @assert @isdefined disturbance_signals
                extended[j] = vcat(x0_vec[j], disturbance_signals[j], control_signals[j])
            else
                extended[j] = vcat(x0_vec[j], control_signals[j])
            end
        end

        T = i < iterations ? (t + τ) : tend(time_span)

        # simulate system for the next period
        simulations[i] = _solve_ensemble(ivp, extended, (t, T); inplace=inplace)

        # project to state variables
        for j in 1:trajectories
            ode_solution = simulations[i].u[j]
            final_extended = ode_solution.u[end]
            x0_vec[j] = final_extended[st_vars]
        end

        # advance time
        t = T
    end

    return EnsembleSimulationSolution(simulations, all_controls, all_disturbances)
end

# defined in `ClosedLoopReachabilityOrdinaryDiffEqExt.jl`
function _initialize_simulation_container(iterations)
    mod = isdefined(Base, :get_extension) ?
          Base.get_extension(@__MODULE__, :ClosedLoopReachabilityOrdinaryDiffEqExt) : @__MODULE__
    require(mod, :OrdinaryDiffEq; fun_name="simulate")
    return nothing
end

# defined in `ClosedLoopReachabilityOrdinaryDiffEqExt.jl`
function _solve_ensemble(ivp, extended, tspan; kwargs...)
    mod = isdefined(Base, :get_extension) ?
          Base.get_extension(@__MODULE__, :ClosedLoopReachabilityOrdinaryDiffEqExt) : @__MODULE__
    require(mod, :OrdinaryDiffEq; fun_name="simulate")
    return nothing
end

# defined in `ClosedLoopReachabilityOrdinaryDiffEqPlotsExt.jl`
function plot_simulation!(fig, sim; vars=nothing, output_map=nothing, kwargs...)
    mod = isdefined(Base, :get_extension) ?
          Base.get_extension(@__MODULE__, :ClosedLoopReachabilityOrdinaryDiffEqPlotsExt) :
          @__MODULE__
    require(mod, [:OrdinaryDiffEq, :Plots]; fun_name="plot_simulation!")
    return nothing
end
