module ClosedLoopReachabilityOrdinaryDiffEqExt

import ClosedLoopReachability
import ClosedLoopReachability.ReachabilityAnalysis as RA

@static if isdefined(Base, :get_extension)
    import OrdinaryDiffEq
    import OrdinaryDiffEq.SciMLBase
else
    import .OrdinaryDiffEq
    import .OrdinaryDiffEq.SciMLBase
end
const ODE = OrdinaryDiffEq
const SMLB = SciMLBase

if isdefined(OrdinaryDiffEq, :controls)
    # before v7, DE had deps importing ModelingToolkit, which exports `controls`
    @static if isdefined(Base, :get_extension)
        import OrdinaryDiffEq: controls
    else
        import .OrdinaryDiffEq: controls
    end
end

function ClosedLoopReachability._initialize_simulation_container(iterations::Int)
    return Vector{SMLB.EnsembleSolution}(undef, iterations)
end

# simulation of multiple trajectories for an ODE system and a time span
# currently we can't use this method from RA because the sampling should be made from outside the function
function ClosedLoopReachability._solve_ensemble(ivp, X0_samples::Vector, tspan;
                                                trajectories_alg=ODE.Tsit5(),
                                                ensemble_alg=SMLB.EnsembleThreads(),
                                                inplace=true,
                                                kwargs...)
    if inplace
        field = RA.inplace_field!(ivp)  # NOTE: this is an internal function
    else
        field = RA.outofplace_field(ivp)  # NOTE: this is an internal function
    end

    # the third argument `repeat` is not needed here
    _prob_func(prob, i, _) = ODE.remake(prob; u0=X0_samples[i])  # OrdinaryDiffEq v6
    _prob_func(prob, ctx) = ODE.remake(prob; u0=X0_samples[ctx.sim_id])  # OrdinaryDiffEq v7
    ensemble_prob = SMLB.EnsembleProblem(SMLB.ODEProblem(field, first(X0_samples), tspan);
                                         prob_func=_prob_func)
    return ODE.solve(ensemble_prob, trajectories_alg, ensemble_alg;
                     trajectories=length(X0_samples))
end

end  # module
