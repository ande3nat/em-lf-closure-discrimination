# EM-LF Discrimination

Code for a paper in preparation by Nathan Anderson and Pushkin Kachroo
(University of Nevada, Las Vegas).

**Status: work in progress.** The paper is being written; the code here covers the
deterministic analysis, including results for sections that are not yet written up.
Results should be treated as preliminary until the paper is complete.

## What the project asks

Does the theory of money decide whether a leverage-leaning interest-rate rule
stabilizes or destabilizes the economy?

The model is a continuous-time macroeconomic system in output `Y`, loans `L` and the
policy rate `i`, with a Kaldorian S-shaped investment function. The same model is
closed two ways:

- **Endogenous money (EM):** loans create deposits, so money is identically the
  stock of loans.
- **Loanable funds (LF):** lending is constrained by prior saving.

The central bank follows the same rule in both closures, with a gain `phi_l` on
leverage. The analysis shows that under the EM closure the rule drives the system
through a Hopf bifurcation, located in closed form (`phi_l* = 0.3631` at the baseline
calibration) and found to be subcritical (a hard onset with hysteresis), while under
the LF closure the same gain is inert at the baseline and the equilibrium stays stable
across the policy plane.

## Repository organization

```
EM-LF-Discrimination/
  code/        the analysis scripts (Python), numbered by step of the analysis,
               plus two small arrays written by one script and read by the next
  figures/     figures produced by the scripts
  requirements.txt
```

Script names begin with the step number of the analysis (`03_...` is step 3), then
the sub-step. Sub-step numbers follow the analysis as it was carried out, so not
every number has a script. There is no step 7 in this repository: that part of the
program was moved to planned follow-on work.

## The scripts

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `01_Equilibrium_check.py` | Solves the equilibrium under both closures and checks the calm baseline | printed check |
| 2 | `02_2-6_verify.py` | Symbolic verification of the EM and LF Jacobians | printed check |
| 3 | `03_1_HGenuine.py` | Confirms the Hopf bifurcation is genuine, with by-hand cross-checks | printed check |
| 3 | `03_2_PhiY_gate__ver.py` | Verifies the gate condition on the output gain | printed check |
| 3 | `03_3_robustness.py` | Closed-form Hopf location against bisection across the robustness box | printed check |
| 4 | `04_1_policy_plane.py` | The policy plane with the closed-form EM Hopf line | `policy_plane_lambda0.png` |
| 4 | `04_1_policy_plane_with_b.py` | The policy plane with pass-through: LF guarantee, regime shares | `plane_2a_anchored.png`, `plane_3d_surfaces.png`, `plane_flipbook.png` |
| 5 | `05_1_coeff_calcs.py` | Characteristic-polynomial coefficients of the LF Jacobian at baseline | printed values |
| 5 | `05_3_EtaS_interaction.py` | Pass-through level at which LF first destabilizes; interaction with the leverage-spread channel | printed values |
| 5 | `05_6_sweet_eta.py` | Sensitivity of that threshold to the adjustment speed | printed values |
| 6 | `06_A_sole_conduit.py` | Shows the policy gain acts on the EM spectrum through a single conduit | printed check |
| 6 | `06_B_character_of_instability.py` | Shows the credit-creation loop is necessary for oscillatory instability | printed check |
| 6 | `06_conduit_decomposition.py` | Decomposition of the channels, including cycle frequency and period | printed values |
| 6 | `06_Plus_K_box_sweep.py` | Joint sweep over the investment-channel parameters: strength against composition | printed values |
| 8 | `08_aligned_corner_check.py` | Worst-case discrimination margin over the defensible parameter box | printed values |
| 8 | `08_eta_s_sensitivity_sweep.py` | Sensitivity to the leverage-spread parameter | printed values |
| 9 | `09_3_linear_pqw.py` | Eigenvectors at the Hopf point | printed values |
| 9 | `09_4_non-linear_B_C.py` | Second- and third-order multilinear forms at the Hopf point | `B_arrays.npy`, `C_arrays.npy` |
| 9 | `09_5_Lyapunov_coeff.py` | First Lyapunov coefficient by independent routes (reads the two arrays) | printed verdict |
| 9 | `09_6_simulation_verification.py` | Time-domain simulation check of the hard onset and basin edges | printed check |
| 9 | `09_6_1_plot.py` | Measured bifurcation diagram | `bifurcation_measured.png` |
| 9 | `09_6_2_second_plot.py` | Mirrored bifurcation diagram | `bifurcation_mirrored.png` |

## Running

Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
Each script is self-contained and is run from inside `code/`:

```
cd code
python 01_Equilibrium_check.py
```

`09_4_non-linear_B_C.py` must run before `09_5_Lyapunov_coeff.py`; the arrays it
writes are included so step 9.5 can also be run directly. Figure scripts save their
PNG files into the working directory; the copies in `figures/` are the ones produced
for the paper.

## License

No license is attached yet. The code is public for reading and review; a license
will be added when the paper is published.
