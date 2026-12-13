import copy
import platform
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import casadi as ca
import numpy as np
import pytest
import torch
from acados_template import AcadosOcp

from leap_c.parameters import AcadosParameterManager
from leap_c.parameters.utils import _define_starts_and_ends
from leap_c.torch import (
    AcadosDiffMpcCtx,
    AcadosDiffMpcTorch,
)


def test_initialization_with_stagewise_varying_params(
    diff_mpc_with_stagewise_varying_params: AcadosDiffMpcTorch,
) -> None:
    """Test the initialization of the AcadosImplicitLayer with stagewise varying parameters."""
    assert diff_mpc_with_stagewise_varying_params is not None, (
        "AcadosImplicitLayer with stagewise varying parameters should not be None."
    )


def test_initialization(diff_mpc: AcadosDiffMpcTorch) -> None:
    assert diff_mpc is not None, "diff_mpc should not be None after initialization."


def test_file_management(diff_mpc: AcadosDiffMpcTorch, tol: float = 1e-5) -> None:
    """Test file management of AcadosDiffMpcTorch for solver reloading and code export.

    Args:
        diff_mpc: The differentiable mpc object containing
            the OCP (Optimal Control Problem) and related configurations.
        tol: The tolerance for comparing file modification times.
            Defaults to 1e-5.

    Raises:
        AssertionError: If any of the following conditions are not met:
            - The `c_generated_code` directory does not exist or is not a
                directory.
            - No `.so` files are found in the `c_generated_code` directory.
            - Reloading the solver modifies the `.so` files beyond the specified
                tolerance.
    """
    code_export_directory = Path(diff_mpc.diff_mpc_fun.ocp.code_gen_options.code_export_directory)
    export_directory = code_export_directory.parent

    assert code_export_directory.exists(), "c_generated_code directory does not exist"
    assert code_export_directory.is_dir(), "c_generated_code is not a directory"

    # Get all files in the directory
    system = platform.system()
    if system == "Windows":
        extensions = ["*.dll"]
    elif system == "Darwin":
        extensions = ["*.dylib", "*.so"]  # Support both for robustness
    else:
        extensions = ["*.so"]

    files = []
    for ext in extensions:
        files.extend(f for f in code_export_directory.glob(ext) if f.is_file())

    assert len(files) > 0, "No *.so files found in c_generated_code directory"

    last_modified = files[0].stat().st_mtime

    # Should reload the solver
    AcadosDiffMpcTorch(
        ocp=diff_mpc.diff_mpc_fun.ocp,
        parameter_manager=diff_mpc.parameter_manager,
        initializer=diff_mpc.diff_mpc_fun.initializer,
        export_directory=export_directory,
    )

    reloaded_last_modified = files[0].stat().st_mtime

    assert last_modified - reloaded_last_modified < tol, (
        "The reloaded initialization should not modify the library files."
    )


def test_statelessness(diff_mpc: AcadosDiffMpcTorch) -> None:
    """Test the statelessness of AcadosDiffMpcTorch.

    The test verifies that the layer produces consistent outputs for identical inputs and
    different outputs for modified parameters.

    This test ensures that:
    1. The layer's output changes when global and stagewise parameters are modified.
    2. The layer's output remains consistent for identical inputs, confirming
        stateless behavior.

    Args:
        diff_mpc: The implicit layer to be tested.

    Raises:
        AssertionError: If the layer does not produce different outputs for
                        different parameters or if it does not produce consistent
                        outputs for identical inputs.
    """
    x0 = torch.tensor(
        np.tile(
            A=np.array([0.5, 0.5, 0.5, 0.5]),
            reps=(diff_mpc.diff_mpc_fun.forward_batch_solver.n_batch_current, 1),
        )
    )
    u0 = torch.tensor(
        np.tile(
            A=np.array([0.5, 0.5]),
            reps=(diff_mpc.diff_mpc_fun.forward_batch_solver.n_batch_current, 1),
        )
    )

    p_global = diff_mpc.diff_mpc_fun.ocp.p_global_values

    assert p_global is not None

    p_global = p_global + np.ones(p_global.shape[0]) * 0.01

    p_global = np.tile(
        A=p_global,
        reps=(diff_mpc.diff_mpc_fun.forward_batch_solver.n_batch_current, 1),
    )
    p_global = torch.tensor(p_global, dtype=x0.dtype)

    solutions = []
    solutions.append(diff_mpc(x0=x0, u0=u0))

    solutions.append(
        diff_mpc(
            x0=x0 - 0.01,
            u0=u0 - 0.01,
            params=unflatten_p_global(diff_mpc, p_global),
        )
    )

    solutions.append(diff_mpc(x0=x0, u0=u0))

    assert not np.allclose(solutions[0][-1].detach().numpy(), solutions[1][-1].detach().numpy()), (
        "The solutions should be different due to different parameters."
    )

    for i, field_name in enumerate(["u0", "x", "u", "Q value"], start=1):
        np.testing.assert_allclose(
            solutions[0][i].detach().numpy(),
            solutions[2][i].detach().numpy(),
            err_msg=f"The solutions should have the same {field_name}.",
        )


def test_backup_functionality(diff_mpc: AcadosDiffMpcTorch) -> None:
    """Test the backup functionality of AcadosDiffMpcTorch.

    This test verifies that the backup mechanism in the implicit layer can
    restore a corrupted iterate to a valid state and produce consistent
    solutions. It simulates a scenario where the iterate is corrupted by
    setting its fields to NaN and ensures that the backup functionality
    restores the iterate correctly.

    Args:
        diff_mpc: The AcadosDiffMpcTorch to be tested.

    Raises:
        AssertionError: If the solver does not converge or if the solutions
                        before and after restoration are not consistent.
    """
    reps = (diff_mpc.diff_mpc_fun.forward_batch_solver.n_batch_current, 1)
    x0 = torch.tensor(np.tile(A=np.array([0.5, 0.5, 0.5, 0.5]), reps=reps))
    u0 = torch.tensor(np.tile(A=np.array([0.5, 0.5]), reps=reps))

    solutions = []
    solutions.append(diff_mpc(x0=x0, u0=u0))

    assert np.all(solutions[-1][0].status == 0), "Solver did not converge for all samples."

    # Set the iterate to NaN for all fields
    # This simulates a scenario where the iterate is corrupted
    ctx = copy.deepcopy(solutions[-1][0])
    for field_name in ["x", "u", "z", "sl", "su", "pi", "lam"]:
        original_field = getattr(ctx.iterate, field_name)
        setattr(
            ctx.iterate,
            field_name,
            np.full_like(original_field, np.nan),
        )

    # Test that the backup function can restore the iterate
    solutions.append(diff_mpc(x0=x0, u0=u0, ctx=ctx))

    assert np.all(solutions[-1][0].status == 0), "Solver did not converge for all samples."

    for i, field_name in enumerate(["u0", "x", "u", "Q value"], start=1):
        np.testing.assert_allclose(
            solutions[0][i],
            solutions[1][i],
            rtol=4 * 1e-7,
            err_msg=f"The solutions should have the same {field_name}.",
        )


def test_closed_loop(
    diff_mpc: AcadosDiffMpcTorch,
    diff_mpc_with_stagewise_varying_params: AcadosDiffMpcTorch,
    tol: float = 1e-1,
) -> None:
    """Tests the closed-loop behavior of a system controlled by AcadosDiffMpcTorch.

    This function simulates a closed-loop system for 100 steps, where the control
    inputs are computed using the provided implicit layer. It verifies that the
    solver converges at each step and checks that the system states and control
    inputs stabilize within a specified threshold.

    Args:
        diff_mpc: The implicit layer representing the control system, which includes the solver
        and problem definition.
        diff_mpc_with_stagewise_varying_params: The implicit layer with stagewise varying parameters
        tol: The tolerance for checking the stabilization of states and control inputs.

    Raises:
        AssertionError: If the solver fails to converge at any step or if the
            median of the last 10 states or control inputs exceeds the specified
            threshold.
    """
    for diff_mpc_k in [
        diff_mpc_with_stagewise_varying_params,
        diff_mpc,
    ]:
        ocp = diff_mpc_k.diff_mpc_fun.ocp
        nx = ocp.dims.nx

        x0 = np.array([0.5, 0.5, 0.5, 0.5])
        x = [x0]
        u = []

        # Need first dimension of inputs to be batch size
        n_batch = 1

        p_global = torch.tensor(ocp.p_global_values.reshape(n_batch, ocp.dims.np_global))

        for step in range(100):
            # Need first dimension to be batch size
            x0 = np.array(x[-1].reshape(n_batch, nx))  # type: ignore
            ctx, u0, _, _, _ = diff_mpc_k.forward(
                x0=torch.tensor(x0), params=unflatten_p_global(diff_mpc_k, p_global)
            )  # type: ignore
            assert ctx.status == 0, f"Did not converge to a solution in step {step}"
            u.append(u0.detach().numpy())
            x.append(diff_mpc_k.diff_mpc_fun.forward_batch_solver.ocp_solvers[0].get(1, "x"))

        x = np.array(x)
        u = np.array(u).reshape(100, 2)

        assert np.median(x[-10:, 0]) <= tol, "Median of x[-10:, 0] exceeds threshold"
        assert np.median(x[-10:, 1]) <= tol, "Median of x[-10:, 1] exceeds threshold"
        assert np.median(u[-10:]) <= tol, "Median of u[-10:] exceeds threshold"

    #     fig = plt.figure(figsize=(10, 5))
    #     ax1 = fig.add_subplot(121)
    #     ax1.plot(x[:, 0], label="x[0]")
    #     ax1.plot(x[:, 1], label="x[1]")
    #     ax1.set_title("State Trajectories")
    #     ax1.set_xlabel("Time Step")
    #     ax1.set_ylabel("Position")
    #     ax1.legend()
    #     ax2 = fig.add_subplot(122)
    #     ax2.plot(u[:, 0], label="u[0]")
    #     ax2.plot(u[:, 1], label="u[1]")
    #     ax2.set_title("Control Inputs")
    #     ax2.set_xlabel("Time Step")
    #     ax2.set_ylabel("Control")
    #     ax2.legend()
    #     plt.tight_layout()
    # plt.show()


@dataclass
class GradCheckConfig:
    """Configuration for gradient checking parameters."""

    atol: float = 1e-5
    rtol: float = 1e-3
    eps: float = 1e-6
    raise_exception: bool = True


@dataclass
class AcadosTestInputs:
    """Container for test data tensors."""

    x0: torch.Tensor
    u0: torch.Tensor
    p_global: torch.Tensor


def _setup_test_inputs(
    diff_mpc: AcadosDiffMpcTorch,
    n_batch: int,
    dtype: torch.dtype,
    noise_scale: float,
) -> AcadosTestInputs:
    """Set up test data tensors with proper gradients enabled."""
    ocp = diff_mpc.diff_mpc_fun.ocp

    # Create a seeded generator
    generator = torch.Generator()
    generator.manual_seed(42)

    # Generate noisy global parameters
    loc = torch.tensor(ocp.p_global_values, dtype=dtype).unsqueeze(0).repeat(n_batch, 1)
    scale = noise_scale * loc
    p_global = torch.normal(mean=loc, std=scale, generator=generator).requires_grad_()

    # Setup initial state
    loc = torch.tensor(ocp.constraints.x0, dtype=dtype).unsqueeze(0).repeat(n_batch, 1)
    scale = noise_scale * loc
    x0_batch = torch.normal(mean=loc, std=scale, generator=generator).requires_grad_()

    # Setup initial control
    loc = (
        torch.tensor(np.zeros(ocp.dims.nu), dtype=dtype).unsqueeze(0).repeat(n_batch, 1)  # type: ignore
    )
    scale = noise_scale
    u0_batch = torch.normal(mean=loc, std=scale, generator=generator).requires_grad_()

    assert x0_batch.shape == (n_batch, ocp.dims.nx), (
        f"x0 shape mismatch. Expected: {(n_batch, ocp.dims.nx)}, Got: {x0_batch.shape}"
    )
    assert u0_batch.shape == (n_batch, ocp.dims.nu), (
        f"u0 shape mismatch. Expected: {(n_batch, ocp.dims.nu)}, Got: {u0_batch.shape}"
    )
    assert p_global.shape == (n_batch, ocp.dims.np_global), (
        f"p_global shape mismatch. Expected: {(n_batch, ocp.dims.np_global)}, \
        Got: {p_global.shape}"
    )
    assert x0_batch.requires_grad, "x0_batch should require gradients"
    assert u0_batch.requires_grad, "u0_batch should require gradients"
    assert p_global.requires_grad, "p_global should require gradients"

    return AcadosTestInputs(x0=x0_batch, u0=u0_batch, p_global=p_global)


def test_forward(
    diff_mpc: AcadosDiffMpcTorch,
    diff_mpc_with_stagewise_varying_params: AcadosDiffMpcTorch,
    n_batch: int = 4,
    dtype: torch.dtype = torch.float64,
    noise_scale: float = 0.05,
    verbosity: int = 0,
) -> None:
    """Test the forward method of AcadosDiffMpcTorch with different input combinations.

    Args:
        diff_mpc: The differentiable mpc to test
        diff_mpc_with_stagewise_varying_params: The differentiable mpc with stagewise varying params
        n_batch: Number of batch samples
        dtype: PyTorch data type for tensors
        noise_scale: Scale factor for noise added to parameters
        test_all_variants: If True, test all forward call variants
        verbosity: Level of verbosity for test output
    """

    def _run_single_forward_test(
        diff_mpc: AcadosDiffMpcTorch,
        forward_kwargs: dict[str, torch.Tensor],
        expected_output_type: str,
        n_batch: int,
        acados_ocp: AcadosOcp,
    ) -> None:
        """Run a single forward test with given parameters."""
        # Call forward method
        ctx, u0, x, u, value = diff_mpc(**forward_kwargs)

        # Validate solver status
        assert np.all(ctx.status == 0), f"Forward method failed with status {ctx.status}"

        # Validate output types
        assert isinstance(ctx, AcadosDiffMpcCtx), "ctx should be an instance of AcadosDiffMpcCtx"
        assert isinstance(u0, torch.Tensor), "u0 should be a torch.Tensor"
        assert isinstance(x, torch.Tensor), "x should be a torch.Tensor"
        assert isinstance(u, torch.Tensor), "u should be a torch.Tensor"
        assert isinstance(value, torch.Tensor), "value should be a torch.Tensor"

        expected_u0_shape = (n_batch, acados_ocp.dims.nu)
        assert u0.shape == expected_u0_shape, (
            f"u0 shape mismatch. Expected: {expected_u0_shape}, Got: {u0.shape}"
        )

        expected_x_shape = (
            n_batch,
            (acados_ocp.solver_options.N_horizon + 1),  # type: ignore
            acados_ocp.dims.nx,
        )
        assert x.shape == expected_x_shape, (
            f"x shape mismatch. Expected: {expected_x_shape}, Got: {x.shape}"
        )

        expected_u_shape = (
            n_batch,
            acados_ocp.solver_options.N_horizon,
            acados_ocp.dims.nu,
        )
        assert u.shape == expected_u_shape, (
            f"u shape mismatch. Expected: {expected_u_shape}, Got: {u.shape}"
        )

        # Validate value shape (same for both V and Q)
        expected_value_shape = (n_batch, 1)
        assert value.shape == expected_value_shape, (
            f"{expected_output_type} shape mismatch. Expected: {expected_value_shape}"
            f", Got: {value.shape}"
        )

    for diff_mpc_k in [diff_mpc_with_stagewise_varying_params, diff_mpc]:
        acados_ocp = diff_mpc_k.diff_mpc_fun.ocp
        n_batch = diff_mpc_k.diff_mpc_fun.forward_batch_solver.n_batch_current

        # Setup test data
        test_inputs = _setup_test_inputs(diff_mpc_k, n_batch, dtype, noise_scale)

        # Define test cases
        test_cases = [
            {
                "name": "x0_only",
                "kwargs": {"x0": test_inputs.x0},
                "expected_output": "V",
            },
            {
                "name": "x0_and_u0",
                "kwargs": {"x0": test_inputs.x0, "u0": test_inputs.u0},
                "expected_output": "Q",
            },
            {
                "name": "x0_and_p_global",
                "kwargs": {
                    "x0": test_inputs.x0,
                    "params": unflatten_p_global(diff_mpc_k, test_inputs.p_global),
                },
                "expected_output": "V",
            },
            {
                "name": "all_parameters",
                "kwargs": {
                    "x0": test_inputs.x0,
                    "u0": test_inputs.u0,
                    "params": unflatten_p_global(diff_mpc_k, test_inputs.p_global),
                },
                "expected_output": "Q",
            },
        ]

        for test_case in test_cases:
            if verbosity > 0:
                print(f"Testing forward call: {test_case['name']}")

            _run_single_forward_test(
                diff_mpc_k,
                test_case["kwargs"],
                test_case["expected_output"],
                n_batch,
                acados_ocp,
            )


def test_sensitivity(
    diff_mpc: AcadosDiffMpcTorch,
    diff_mpc_with_stagewise_varying_params: AcadosDiffMpcTorch,
    n_batch: int = 4,
    max_batch_size: int = 10,
    dtype: torch.dtype = torch.float64,
    noise_scale: float = 0.1,
) -> None:
    """Test sensitivity of AcadosDiffMpcTorch to changes in parameters.

    Args:
        diff_mpc: The differentiable mpc to test
        diff_mpc_with_stagewise_varying_params: The differentiable mpc with stagewise varying params
        n_batch: Number of batch samples to generate
        max_batch_size: Maximum allowed batch size for performance
        dtype: PyTorch data type for tensors
        noise_scale: Scale factor for noise added to parameters
    """
    # Validate batch size
    if n_batch > max_batch_size:
        error_message = (
            f"Batch size {n_batch} exceeds maximum {max_batch_size}. "
            "Large batch sizes make the test very slow."
        )
        raise ValueError(error_message)

    for diff_mpc_k in [
        diff_mpc_with_stagewise_varying_params,
        diff_mpc,
    ]:
        # Setup test data
        test_inputs = _setup_test_inputs(diff_mpc_k, n_batch, dtype, noise_scale)

        ctx, _u0, _x, _u, _value = diff_mpc_k.forward(x0=test_inputs.x0)

        results = {
            field: diff_mpc_k.diff_mpc_fun.sensitivity(ctx=ctx, field_name=field)  # type: ignore
            for field in ["dvalue_dp_global", "dvalue_dx0"]
        }

        assert results["dvalue_dp_global"].shape == (
            n_batch,
            1,
            diff_mpc_k.diff_mpc_fun.ocp.dims.np_global,
        ), (
            f"dvalue_dp_global shape mismatch. Expected: \
                {(n_batch, diff_mpc_k.diff_mpc_fun.ocp.dims.np_global)}, "
            f"Got: {results['dvalue_dp_global'].shape}"
        )

        assert results["dvalue_dx0"].shape == (
            n_batch,
            1,
            diff_mpc_k.diff_mpc_fun.ocp.dims.nx,
        ), (
            "dvalue_dx0 shape mismatch. Expected: "
            f"{(n_batch, diff_mpc_k.diff_mpc_fun.ocp.dims.nx)},"
            " "
            f"Got: {results['dvalue_dx0'].shape}"
        )

        ctx, _u0, _x, _u, _value = diff_mpc_k.forward(x0=test_inputs.x0, u0=test_inputs.u0)
        results["dvalue_du0"] = diff_mpc_k.diff_mpc_fun.sensitivity(
            ctx=ctx, field_name="dvalue_du0"
        )

        assert results["dvalue_du0"].shape == (
            n_batch,
            1,
            diff_mpc_k.diff_mpc_fun.ocp.dims.nu,
        ), (
            "dvalue_du0 shape mismatch. Expected: "
            f"{(n_batch, diff_mpc_k.diff_mpc_fun.ocp.dims.nu)},"
            " "
            f"Got: {results['dvalue_du0'].shape}"
        )


def test_jacobian_matches_sensitivity(
    diff_mpc_with_stagewise_varying_params: AcadosDiffMpcTorch,
    n_batch: int = 2,
    dtype: torch.dtype = torch.float64,
) -> None:
    """Test that ``torch.autograd.functional.jacobian`` matches low-level acados sensitivities.

    Runs the check for both a *global* differentiable parameter (``xref_e``) and a *stage-varying*
    one (``xref``). For each, ``du0/dp`` and ``dvalue/dp`` retrieved via:
      - ``diff_mpc_fun.sensitivity(ctx, "du0_dp_global")`` (ground truth from acados adjoint).
      - ``functional.jacobian`` cold (no ctx, fresh forward solve).
      - ``functional.jacobian`` warm (ctx warmstart).
      - ``functional.jacobian`` with intermediate no-op ops on the param (distracting graph nodes).

    All paths must agree within ``atol=1e-6``.
    """
    for param_name in ["xref_e", "xref"]:  # global, then stage-varying
        _check_jacobian_matches_sensitivity(
            diff_mpc_with_stagewise_varying_params, param_name, n_batch, dtype
        )


def _check_jacobian_matches_sensitivity(
    diff_mpc: AcadosDiffMpcTorch,
    param_name: str,
    n_batch: int,
    dtype: torch.dtype,
) -> None:
    """Check ``functional.jacobian`` against acados sensitivities for a single parameter.

    Handles both global parameters (override shape ``(B, ds)``) and stage-varying ones
    (override shape ``(B, Np1, ds)``, whose stage blocks occupy a single contiguous,
    stage-major slice of ``p_global``).
    """
    ocp = diff_mpc.diff_mpc_fun.ocp
    manager = diff_mpc.parameter_manager
    indices = manager._differentiable_parameter_store.indices
    param_def = manager.parameters[param_name]
    assert param_name in manager.differentiable_parameter_names, (
        f"{param_name} not in differentiable params: {manager.differentiable_parameter_names}"
    )

    # Build x0 and an in-bounds differentiable-param override (default + 0.1).
    x0 = torch.tensor(ocp.constraints.x0, dtype=dtype).unsqueeze(0).repeat(n_batch, 1)
    base = torch.tensor(param_def.default, dtype=dtype) + 0.1  # (ds,)

    if param_def.is_stage_varying:
        # Stage-varying override must have shape (B, Np1, ds); its blocks occupy a single
        # contiguous p_global slice, laid out stage-major (matching a row-major (Np1, ds) flatten).
        starts, ends = _define_starts_and_ends(param_def.splits, manager.N_horizon)
        blocks = list(zip(starts, ends))  # [(0, 0), ..., (9, 9)]
        Np1 = (
            param_def.splits[-1] + 1
            if isinstance(param_def.splits, list)
            else manager.N_horizon + 1
        )
        param = base.reshape(1, 1, -1).repeat(n_batch, Np1, 1).detach().requires_grad_(True)
        s = indices[f"{param_name}_{blocks[0][0]}_{blocks[0][1]}"][0]
        e = indices[f"{param_name}_{blocks[-1][0]}_{blocks[-1][1]}"][1]
    else:
        param = base.unsqueeze(0).repeat(n_batch, 1).detach().requires_grad_(True)  # (B, ds)
        s, e = indices[param_name]

    # Ground truth: low-level acados sensitivity, sliced to this param's p_global block(s).
    ctx, _u0, _x, _u, _value = diff_mpc(x0=x0, params={param_name: param})
    du0_dp_global = torch.as_tensor(diff_mpc.diff_mpc_fun.sensitivity(ctx, "du0_dp_global"))
    dvalue_dp_global = torch.as_tensor(diff_mpc.diff_mpc_fun.sensitivity(ctx, "dvalue_dp_global"))
    du0_dp_ref = du0_dp_global[:, :, s:e]  # (B, nu, width)
    dvalue_dp_ref = dvalue_dp_global[:, :, s:e]  # (B, 1, width)

    # Helper: extract per-batch Jacobian, flattened to match the p_global slice order.
    def _extract_batch_jac(jac: torch.Tensor) -> torch.Tensor:
        # jac: (B, K, B, *param_dims) -> (B, K, *param_dims) -> (B, K, prod(param_dims))
        diag = jac[torch.arange(n_batch), :, torch.arange(n_batch)]
        return diag.reshape(n_batch, diag.shape[1], -1)

    # Cold jacobian (no ctx)
    j_u0_cold = _extract_batch_jac(
        torch.autograd.functional.jacobian(
            lambda p: diff_mpc(x0=x0, params={param_name: p})[1], param
        )
    )
    j_val_cold = _extract_batch_jac(
        torch.autograd.functional.jacobian(
            lambda p: diff_mpc(x0=x0, params={param_name: p})[4], param
        )
    )

    # Warm jacobian (with ctx warmstart)
    j_u0_warm = _extract_batch_jac(
        torch.autograd.functional.jacobian(
            lambda p: diff_mpc(x0=x0, params={param_name: p}, ctx=ctx)[1], param
        )
    )
    j_val_warm = _extract_batch_jac(
        torch.autograd.functional.jacobian(
            lambda p: diff_mpc(x0=x0, params={param_name: p}, ctx=ctx)[4], param
        )
    )

    # Distracting intermediate ops (no-op on values, but adds graph nodes)
    j_u0_distract = _extract_batch_jac(
        torch.autograd.functional.jacobian(
            lambda p: diff_mpc(x0=x0, params={param_name: p * 1.0 + 0.0 - 0.0})[1], param
        )
    )
    j_val_distract = _extract_batch_jac(
        torch.autograd.functional.jacobian(
            lambda p: diff_mpc(x0=x0, params={param_name: p * 1.0 + 0.0 - 0.0})[4], param
        )
    )

    # Compare all paths
    for name, (j_u0, j_val) in {
        "cold": (j_u0_cold, j_val_cold),
        "warm": (j_u0_warm, j_val_warm),
        "distract": (j_u0_distract, j_val_distract),
    }.items():
        err_u0 = (j_u0 - du0_dp_ref).abs().max().item()
        err_val = (j_val - dvalue_dp_ref).abs().max().item()
        assert err_u0 < 1e-6, (
            f"du0/dp mismatch ({param_name}, {name}): max err={err_u0:.2e} (tol=1e-6)"
        )
        assert err_val < 1e-6, (
            f"dvalue/dp mismatch ({param_name}, {name}): max err={err_val:.2e} (tol=1e-6)"
        )


def check_gradients(
    diff_mpc: AcadosDiffMpcTorch,
    n_batch: int = 4,
    max_batch_size: int = 10,
    dtype: torch.dtype = torch.float64,
    noise_scale: float = 0.1,
):
    # Validate batch size
    if n_batch > max_batch_size:
        error_message = (
            f"Batch size {n_batch} exceeds maximum {max_batch_size}. "
            "Large batch sizes make the test very slow."
        )
        raise ValueError(error_message)

    def _create_backward_test_function(
        forward_func: Callable, output_selector: Callable[[tuple], torch.Tensor]
    ) -> Callable:
        """Create a test function that returns (output, status) tuple."""

        def test_func(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
            result = forward_func(*args, **kwargs)
            ctx = result[0]

            # Validate solver status
            assert np.all(ctx.status == 0), f"Forward method failed with status {ctx.status}"
            output = output_selector(result)
            return output, torch.tensor(ctx.status, dtype=torch.float64)

        return test_func

    # note: result 0:ctx, 1:u0, 2:x, 3:u, 4:value
    def _create_du0dx0_test(diff_mpc: AcadosDiffMpcTorch) -> Callable:
        """Create test function for du0/dx0 gradient."""

        def forward_func(x0):
            return diff_mpc.forward(x0=x0)

        return _create_backward_test_function(forward_func, lambda result: result[1])  # u0

    def _create_dVdx0_test(diff_mpc: AcadosDiffMpcTorch) -> Callable:
        """Create test function for dV/dx0 gradient."""

        def forward_func(x0):
            return diff_mpc.forward(x0=x0)

        return _create_backward_test_function(forward_func, lambda result: result[4])  # value

    def _create_dQdx0_test(diff_mpc: AcadosDiffMpcTorch, u0: torch.Tensor) -> Callable:
        """Create test function for dQ/dx0 gradient."""

        def forward_func(x0):
            return diff_mpc.forward(x0=x0, u0=u0)

        return _create_backward_test_function(forward_func, lambda result: result[4])  # value

    def _create_du0dp_global_test(diff_mpc: AcadosDiffMpcTorch, x0: torch.Tensor) -> Callable:
        """Create test function for du0/dp_global gradient."""

        def forward_func(p_global):
            return diff_mpc.forward(x0=x0, params=unflatten_p_global(diff_mpc, p_global))

        return _create_backward_test_function(forward_func, lambda result: result[1])  # u0

    def _create_dVdp_global_test(diff_mpc: AcadosDiffMpcTorch, x0: torch.Tensor) -> Callable:
        """Create test function for dV/dp_global gradient."""

        def forward_func(p_global):
            return diff_mpc.forward(x0=x0, params=unflatten_p_global(diff_mpc, p_global))

        return _create_backward_test_function(forward_func, lambda result: result[4])  # value

    def _create_dQdp_global_test(
        diff_mpc: AcadosDiffMpcTorch, x0: torch.Tensor, u0: torch.Tensor
    ) -> Callable:
        """Create test function for dQ/dp_global gradient."""

        def forward_func(p_global):
            return diff_mpc.forward(x0=x0, u0=u0, params=unflatten_p_global(diff_mpc, p_global))

        return _create_backward_test_function(forward_func, lambda result: result[4])  # value

    def _create_dQdu0_test(
        diff_mpc: AcadosDiffMpcTorch, x0: torch.Tensor, p_global: torch.Tensor
    ) -> Callable:
        """Create test function for dQ/du0 gradient."""

        def forward_func(u0):
            return diff_mpc.forward(x0=x0, u0=u0, params=unflatten_p_global(diff_mpc, p_global))

        return _create_backward_test_function(forward_func, lambda result: result[4])  # value

    def _create_dxdp_global_test(diff_mpc: AcadosDiffMpcTorch, x0: torch.Tensor) -> Callable:
        """Create test function for dx/dp_global gradient."""

        def forward_func(p_global):
            return diff_mpc.forward(x0=x0, params=unflatten_p_global(diff_mpc, p_global))

        return _create_backward_test_function(forward_func, lambda result: result[2])  # x

    def _create_dudp_global_test(diff_mpc: AcadosDiffMpcTorch, x0: torch.Tensor) -> Callable:
        """Create test function for du/dp_global gradient."""

        def forward_func(p_global):
            return diff_mpc.forward(x0=x0, params=unflatten_p_global(diff_mpc, p_global))

        return _create_backward_test_function(forward_func, lambda result: result[3])  # u

    def _create_dhvacudp_global_test(diff_mpc: AcadosDiffMpcTorch, x0: torch.Tensor) -> Callable:
        """Create test function for dfakeu/dp_global gradient."""

        def forward_func(p_global):
            return diff_mpc.forward(x0=x0, params=unflatten_p_global(diff_mpc, p_global))

        return _create_backward_test_function(
            forward_func,
            lambda result: result[2],  # [:, 1, 3][:, None]
        )

    test_inputs = _setup_test_inputs(diff_mpc, n_batch, dtype, noise_scale)

    # TODO: Sensitivities with respect to different parameters have different scales
    # that lead to different tolerances and step sizes for the parameters. At the moment,
    # we use a single set of tolerances and step sizes for all parameters.

    test_cases = [
        (
            "dV/dx0",
            _create_dVdx0_test(diff_mpc),
            test_inputs.x0,
            GradCheckConfig(atol=1e-3),
        ),
        (
            "du0/dx0",
            _create_du0dx0_test(diff_mpc),
            test_inputs.x0,
            GradCheckConfig(atol=1e-3),
        ),
        (
            "dQ/dx0",
            _create_dQdx0_test(diff_mpc, test_inputs.u0),
            test_inputs.x0,
            GradCheckConfig(atol=1e-3),
        ),
        (
            "du0/dp_global",
            _create_du0dp_global_test(diff_mpc, test_inputs.x0),
            test_inputs.p_global,
            GradCheckConfig(atol=1e-2),
        ),
        (
            "dV/dp_global",
            _create_dVdp_global_test(diff_mpc, test_inputs.x0),
            test_inputs.p_global,
            GradCheckConfig(atol=1e-3),
        ),
        (
            "dQ/dp_global",
            _create_dQdp_global_test(diff_mpc, test_inputs.x0, test_inputs.u0),
            test_inputs.p_global,
            GradCheckConfig(atol=1e-3),
        ),
        (
            "dQ/du0",
            _create_dQdu0_test(diff_mpc, test_inputs.x0, test_inputs.p_global),
            test_inputs.u0,
            GradCheckConfig(atol=1e-3),
        ),
        (
            "dx/dp_global",
            _create_dxdp_global_test(diff_mpc, test_inputs.x0),
            test_inputs.p_global,
            GradCheckConfig(atol=1e-2),
        ),
        (
            "du/dp_global",
            _create_dudp_global_test(diff_mpc, test_inputs.x0),
            test_inputs.p_global,
            GradCheckConfig(atol=2 * 1e-2),
        ),
    ]

    # Run gradient checks
    for test_name, test_func, test_input, config in test_cases:
        torch.autograd.gradcheck(
            func=test_func,
            inputs=test_input,
            atol=config.atol,
            rtol=config.rtol,
            eps=config.eps,
            raise_exception=True,
        )


def create_grid(offset, num):
    return 1e-3 * np.linspace(0, 1, num=num) + offset - 5 * 1e-4


def test_backward_lmpc(
    diff_mpc: AcadosDiffMpcTorch,
    diff_mpc_with_stagewise_varying_params: AcadosDiffMpcTorch,
    n_batch: int = 4,
    max_batch_size: int = 10,
    dtype: torch.dtype = torch.float64,
    noise_scale: float = 0.1,
) -> None:
    """Test backward pass of AcadosDiffMpcTorch using finite differences.

    Args:
        diff_mpc: The differentiable mpc to test
        diff_mpc_with_stagewise_varying_params: The differentiable mpc with stagewise varying params
        n_batch: Number of batch samples to generate
        max_batch_size: Maximum allowed batch size for performance
        dtype: PyTorch data type for tensors
        noise_scale: Scale factor for noise added to parameters
    """
    check_gradients(diff_mpc, n_batch, max_batch_size, dtype, noise_scale)
    check_gradients(
        diff_mpc_with_stagewise_varying_params, n_batch, max_batch_size, dtype, noise_scale
    )


def test_backward_nmpc(
    diff_mpc_indefinite_hess: AcadosDiffMpcTorch,
    diff_mpc_indefinite_hess_stagewise: AcadosDiffMpcTorch,
    n_batch: int = 4,
    max_batch_size: int = 10,
    dtype: torch.dtype = torch.float64,
    noise_scale: float = 0.1,
) -> None:
    """Test backward pass of AcadosDiffMpcTorch using finite differences.

    Args:
        diff_mpc_indefinite_hess: Differentiable mpc containing an indefinite full hessian.
        diff_mpc_indefinite_hess_stagewise: Like the above mpc, but with stagewise parameters.
        n_batch: Number of batch samples to generate
        max_batch_size: Maximum allowed batch size for performance
        dtype: PyTorch data type for tensors
        noise_scale: Scale factor for noise added to parameters
    """
    print("Check non-stagewise diff_mpc===========================")
    check_gradients(diff_mpc_indefinite_hess, n_batch, max_batch_size, dtype, noise_scale)
    print("Check stagewise diff_mpc===============================")
    check_gradients(diff_mpc_indefinite_hess_stagewise, n_batch, max_batch_size, dtype, noise_scale)


def create_simple_diff_mpc(N_horizon: int = 5):
    """Creates a minimal differentiable MPC for testing parameter gradients."""
    ocp = AcadosOcp()
    pm = AcadosParameterManager(N_horizon=N_horizon)

    # define simple model
    x = ca.SX.sym("x", 2)
    u = ca.SX.sym("u", 1)

    # system x_{k+1} = x_k + u_k
    ocp.model.name = "simple_test_in_suite"
    ocp.model.x = x
    ocp.model.u = u
    ocp.model.disc_dyn_expr = ca.vertcat(x[1], u[0])

    # dummy param to avoid empty self.p crash
    _ = pm.register_parameter(
        "dummy_non_differentiable", default=np.array([1.0]), differentiable=False
    )

    Q_param = pm.register_parameter("Q", default=np.array([1.0, 1.0]), differentiable=True)
    R_param = pm.register_parameter("R", default=np.array([0.1]), differentiable=True)

    ocp.cost.cost_type = "EXTERNAL"
    ocp.cost.cost_type_e = "EXTERNAL"

    ocp.model.cost_expr_ext_cost = (
        Q_param[0] * x[0] ** 2 + Q_param[1] * x[1] ** 2 + R_param[0] * u[0] ** 2
    )
    ocp.model.cost_expr_ext_cost_e = Q_param[0] * x[0] ** 2 + Q_param[1] * x[1] ** 2

    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = "SQP"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = "EXACT"
    ocp.solver_options.tf = 5.0
    ocp.solver_options.N_horizon = N_horizon

    ocp.constraints.x0 = np.array([1.0, 1.0])
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.lbu = np.array([-1e10])
    ocp.constraints.ubu = np.array([1e10])

    return AcadosDiffMpcTorch(ocp=ocp, parameter_manager=pm)


def unflatten_p_global(
    diff_mpc: AcadosDiffMpcTorch,
    p_global: torch.Tensor,
) -> dict[str, torch.Tensor]:
    pm = diff_mpc.parameter_manager
    indices = pm._differentiable_parameter_store.indices
    params = {}
    for name in pm.differentiable_parameter_names:
        param_def = pm.parameters[name]
        if param_def.is_stage_varying:
            starts, ends = _define_starts_and_ends(splits=param_def.splits, N_horizon=pm.N_horizon)
            split_pieces = []
            for start, end in zip(starts, ends):
                key = f"{name}_{start}_{end}"
                s, e = indices[key]
                n_stages = end - start + 1
                val = p_global[:, s:e]
                split_pieces.append(val.unsqueeze(1).expand(-1, n_stages, -1))
            reconstructed = torch.cat(split_pieces, dim=1)
            if reconstructed.shape[-1] == 1:
                reconstructed = reconstructed.squeeze(-1)
            params[name] = reconstructed
        else:
            s, e = indices[name]
            params[name] = p_global[:, s:e]
    return params


def test_params_dict_backward_simple() -> None:
    diff_mpc = create_simple_diff_mpc(N_horizon=5)

    x0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)

    # Test Focus: Pass parameters dict
    Q_tensor = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    R_tensor = torch.tensor([[0.1]], dtype=torch.float64, requires_grad=True)
    dummy_tensor = torch.tensor([[[1.0]] * 6], dtype=torch.float64, requires_grad=False)

    params = {"Q": Q_tensor, "R": R_tensor, "dummy_non_differentiable": dummy_tensor}

    _ctx, _u0, _xs, _us, value = diff_mpc(x0=x0, params=params)

    loss = value.sum()
    loss.backward()

    assert Q_tensor.grad is not None
    assert R_tensor.grad is not None
    assert not torch.isnan(Q_tensor.grad).any()
    assert not torch.isnan(R_tensor.grad).any()


def test_repr_module() -> None:
    """repr(module) shows the AcadosDiffMpcTorch header, extra_repr, I/O rows, and params."""
    diff_mpc = create_simple_diff_mpc(N_horizon=5)
    r = repr(diff_mpc)

    # Header line.
    assert "AcadosDiffMpcTorch(" in r
    # extra_repr line with concrete dims.
    assert "N_horizon=5, nx=2, nu=1, casadi_type='SX'" in r
    # I/O rows.
    assert "x0" in r and "initial states" in r
    assert "u0" in r
    assert "value" in r and "V(x0)" in r and "Q(x0, u0)" in r
    # Embedded manager sections: at least one param name appears, no manager header line.
    assert "Q" in r
    assert "R" in r
    assert "AcadosParameterManager(" not in r
    # The parameters section is present.
    assert "  parameters:" in r


def test_guard_non_differentiable_requires_grad_raises() -> None:
    diff_mpc = create_simple_diff_mpc(N_horizon=5)

    x0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    dummy_tensor = torch.tensor([[[1.0]] * 6], dtype=torch.float64, requires_grad=True)

    params = {"dummy_non_differentiable": dummy_tensor}

    with pytest.raises(ValueError) as excinfo:
        diff_mpc(x0=x0, params=params)

    msg = str(excinfo.value)
    assert "requires_grad=True" in msg
    assert "differentiable=True" in msg


def test_guard_non_differentiable_detached_works() -> None:
    diff_mpc = create_simple_diff_mpc(N_horizon=5)

    x0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    dummy_tensor = torch.tensor([[[1.0]] * 6], dtype=torch.float64, requires_grad=True).detach()

    params = {"dummy_non_differentiable": dummy_tensor}

    ctx, _u0, _xs, _us, _value = diff_mpc(x0=x0, params=params)

    assert np.all(ctx.status == 0)


def test_guard_non_differentiable_numpy_works() -> None:
    diff_mpc = create_simple_diff_mpc(N_horizon=5)

    x0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    dummy_array = np.array([[[1.0]] * 6], dtype=np.float64)

    params = {"dummy_non_differentiable": dummy_array}
    ctx, _u0, _xs, _us, _value = diff_mpc(x0=x0, params=params)

    assert np.all(ctx.status == 0)


def test_guard_differentiable_requires_grad_works() -> None:
    diff_mpc = create_simple_diff_mpc(N_horizon=5)

    x0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    Q_tensor = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    dummy_tensor = torch.tensor([[[1.0]] * 6], dtype=torch.float64, requires_grad=True).detach()

    params = {"Q": Q_tensor, "dummy_non_differentiable": dummy_tensor}
    ctx, _u0, _xs, _us, value = diff_mpc(x0=x0, params=params)

    assert np.all(ctx.status == 0)

    value.sum().backward()
    assert Q_tensor.grad is not None
    assert not torch.isnan(Q_tensor.grad).any()


@pytest.mark.parametrize(
    "x0,u0,needle",
    [
        (torch.zeros(2), None, "x0 must be 2-D"),
        (torch.zeros(4, 3), None, "expected nx=2"),
        (torch.zeros(4, 2), torch.zeros(4), "u0 must be 2-D"),
        (torch.zeros(4, 2), torch.zeros(3, 1), "matching x0"),
        (torch.zeros(4, 2), torch.zeros(4, 2), "expected nu=1"),
    ],
    ids=["x0_1d", "x0_wrong_dim", "u0_1d", "u0_wrong_batch", "u0_wrong_dim"],
)
def test_validate_forward_inputs_raises(
    x0: torch.Tensor, u0: torch.Tensor | None, needle: str
) -> None:
    diff_mpc = create_simple_diff_mpc(N_horizon=5)

    with pytest.raises(ValueError, match=needle):
        diff_mpc(x0=x0, u0=u0)
