# Mathematical Formulation of nuPlan / Flow-Planner Evaluation Metrics  
  
This document formalizes the **closed-loop metrics used by Flow Planner** and the  
additional **nuPlan open-loop metrics**. Each metric is given as (a) a definition, (b) a mathematical  
formulation, (c) its concrete threshold constants, and (d) a *Source / Proof*  
note pointing to the exact repo file/lines where the formula and constants are defined.  
  
Repository: `jainilbavishi24/flowplanner_nuplan`  
  
---  
  
## 0. Notation  
  
- Ego driven/proposed trajectory: sequence of states $x_t = (p_t, \theta_t, v_t, a_t)$  
  where $p_t \in \mathbb{R}^2$ is position, $\theta_t$ heading, $v_t$ speed, $a_t$ acceleration.  
- Expert (log-replay) trajectory states are denoted $\hat{x}_t = (\hat{p}_t, \hat{\theta}_t, \dots)$.  
- Open-loop comparison uses horizon set $H = \{3, 5, 8\}\,\text{s}$ sampled at $f = 1\,\text{Hz}$.  
- $\mathbb{1}[\cdot]$ is the indicator function.  
  
nuPlan provides three evaluation challenges:  
  
1. **Challenge 1 - Open-loop** (`open_loop_boxes`)  
2. **Challenge 2 - Closed-loop non-reactive agents** (`closed_loop_nonreactive_agents`)  
3. **Challenge 3 - Closed-loop reactive agents** (`closed_loop_reactive_agents`)  
  
*Source / Proof:* `nuplan-devkit/docs/competition.md`; challenge configs under  
`nuplan-devkit/nuplan/planning/script/config/simulation/metric_aggregator/`.  

**Scope clarification.** Flow Planner's supplied simulation launcher exposes only
`closed_loop_nonreactive_agents` and `closed_loop_reactive_agents`. Thus the
open-loop metrics below are documented for completeness as nuPlan metrics, not
as metrics that the supplied Flow Planner launcher runs.
  
---  
  
# Part I - nuPlan Open-Loop Metrics (Challenge 1)  
  
Trajectories are downsampled to `comparison_frequency = 1Hz` and compared up to  
`comparison_horizon = [3,5,8]s`.  
  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` line 8.  
  
## 1. Average Displacement Error (ADE) within bound  
  
At each sampled time $t$ and horizon $h \in H$, ADE is the mean pointwise L2  
distance between proposed and expert positions:  
  
$$  
\mathrm{ADE}_t^{(h)} = \frac{1}{|T_h|}\sum_{\tau \in T_h} \lVert p_{t+\tau} - \hat{p}_{t+\tau} \rVert_2  
$$  
  
The scenario ADE is the mean over all sampled times and horizons. Its metric
score is a continuous, threshold-normalized ramp (the separately reported
``within bound`` statistic is Boolean):  
  
$$  
S_{\mathrm{ADE}} = \max\!\left(0,\,1 - \frac{\overline{\mathrm{ADE}}}{\delta_{\mathrm{ADE}}}\right), \qquad  
\delta_{\mathrm{ADE}} = 8\,\text{m}  
$$  
  
*Thresholds:* `max_average_l2_error_threshold = 8m`.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` line 24;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 16;  
impl `.../evaluation_metrics/common/planner_expert_average_l2_error_within_bound.py`.  
  
## 2. Final Displacement Error (FDE) within bound  
  
FDE at time $t$ is the L2 distance at the final horizon point:  
  
$$  
\mathrm{FDE}_t^{(h)} = \lVert p_{t+h} - \hat{p}_{t+h} \rVert_2, \qquad  
S_{\mathrm{FDE}} = \max\!\left(0,\,1 - \frac{\overline{\mathrm{FDE}}}{\delta_{\mathrm{FDE}}}\right),\quad \delta_{\mathrm{FDE}} = 8\,\text{m}  
$$  
  
*Thresholds:* `max_final_l2_error_threshold = 8m`.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` line 25;  
impl `.../common/planner_expert_final_l2_error_within_bound.py`.  
  
## 3. Miss Rate within bound  
  
A sample time is a *miss* if the max pointwise L2 distance over the horizon  
exceeds the horizon-dependent threshold. Miss rate is the fraction of misses:  
  
$$  
\mathrm{MR}^{(h)} = \frac{1}{N}\sum_{t=1}^{N}  
\mathbb{1}\!\left[\ \max_{\tau \in T_h}\lVert p_{t+\tau} - \hat{p}_{t+\tau}\rVert_2 > d_h\ \right]  
$$  
  
$$  
S_{\mathrm{MR}} = \mathbb{1}\!\left[\ \mathrm{MR}^{(h)} \le \delta_{\mathrm{MR}}\ \ \forall h \in H\ \right]  
$$  
  
*Thresholds:* `max_displacement_threshold` $d_h = [6, 8, 16]\,\text{m}$ for $h=[3,5,8]\,\text{s}$;  
`max_miss_rate_threshold` $\delta_{\mathrm{MR}} = 0.3$. This is a **multiplier** metric.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 15, 26;  
`.../common/planner_miss_rate_within_bound.py`.  
  
## 4. Average Heading Error (AHE) within bound  
  
$$  
\mathrm{AHE}_t^{(h)} = \frac{1}{|T_h|}\sum_{\tau \in T_h} \left|\operatorname{wrap}_{[-\pi,\pi)}(\theta_{t+\tau} - \hat{\theta}_{t+\tau})\right|, \qquad  
S_{\mathrm{AHE}} = \max\!\left(0,\,1 - \frac{\overline{\mathrm{AHE}}}{0.8\,\text{rad}}\right)  
$$  
  
*Thresholds:* `max_average_heading_error_threshold = 0.8 rad`.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` line 27;  
`.../common/average_heading_error_within_bound.py`.  
  
## 5. Final Heading Error (FHE) within bound  
  
$$  
\mathrm{FHE}_t^{(h)} = \left|\operatorname{wrap}_{[-\pi,\pi)}(\theta_{t+h} - \hat{\theta}_{t+h})\right|, \qquad  
S_{\mathrm{FHE}} = \max\!\left(0,\,1 - \frac{\overline{\mathrm{FHE}}}{0.8\,\text{rad}}\right)  
$$  
  
*Thresholds:* `max_final_heading_error_threshold = 0.8 rad`.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` line 28;  
`.../common/final_heading_error_within_bound.py`.  
  
---  
  
# Part II - Closed-Loop Metrics (Challenges 2 & 3)  
  
## 6. No ego at-fault collisions  
  
Let $C_{\text{veh}}, C_{\text{vru}}, C_{\text{obj}}$ be the counts of at-fault  
collisions with vehicles, VRUs, and objects. The score is:  
  
$$  
S_{\text{collision}} =  
\begin{cases}  
0 & \text{if } C_{\text{veh}} > 0 \ \text{or}\ C_{\text{vru}} > 0 \ \text{or}\ C_{\text{obj}} > 1 \\  
0.5 & \text{if } C_{\text{obj}} = 1 \ (\text{and no veh/vru collision}) \\  
1 & \text{otherwise}  
\end{cases}  
$$  
  
*Thresholds:* `max_violation_threshold_vru = 0`, `max_violation_threshold_vehicle = 0`,  
`max_violation_threshold_object = 1`. **Multiplier** metric.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 36–38, 64;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 41;  
`.../common/no_ego_at_fault_collisions.py`.  
  
## 7. Drivable area compliance  
  
Let $d_t$ be the max distance of any ego bounding-box corner from the drivable area at frame $t$:  
  
$$  
S_{\text{DAC}} = \mathbb{1}\!\left[\ \max_t d_t < 0.3\,\text{m}\ \right]  
$$  
  
*Thresholds:* `max_violation_threshold = 0.3 m`. **Multiplier** metric.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 40, 65;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 42;  
`.../common/drivable_area_compliance.py`.  
  
## 8. Driving direction compliance  
  
Let $m$ be the ego center movement against the traffic flow over `time_horizon = 1s`:  
  
$$  
S_{\text{DDC}} =  
\begin{cases}  
1 & m < 2\,\text{m} \\  
0.5 & 2\,\text{m} \le m < 6\,\text{m} \\  
0 & m \ge 6\,\text{m}  
\end{cases}  
$$  
  
*Thresholds:* `driving_direction_compliance_threshold = 2 m`,  
`driving_direction_violation_threshold = 6 m`, `time_horizon = 1 s`. **Multiplier** metric.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 42, 66;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 43;  
`.../common/driving_direction_compliance.py`.  
  
## 9. Ego is making progress  
  
Boolean built on the progress ratio $r$ (see §12):  
  
$$  
S_{\text{progress}} = \mathbb{1}\!\left[\ r \ge 0.2\ \right]  
$$  
  
*Thresholds:* `min_progress_threshold = 0.2`. **Multiplier** metric.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 44, 67;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 47;  
`.../common/ego_is_making_progress.py`.  
  
## 10. Time to Collision (TTC) within bound  
  
Ego and tracks are projected forward with `time_step_size = 0.1s` up to  
`time_horizon = 3.0s`. TTC is the first time projected bounding boxes intersect:  
  
$$  
\mathrm{TTC} = \min\{\, k\,\Delta t \;:\; \text{box}_{\text{ego}}(k) \cap \text{box}_{\text{track}}(k) \ne \varnothing \,\}  
$$  
  
$$  
S_{\mathrm{TTC}} = \mathbb{1}\!\left[\ \mathrm{TTC} > \tau_{\min}\ \right], \quad  
\Delta t = 0.1\,\text{s},\ \tau_{\min} = 0.95\,\text{s}  
$$  
  
*Thresholds:* `time_step_size = 0.1s`, `time_horizon = 3.0s`, `least_min_ttc = 0.95s`. **Weight = 5.**  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 46, 68;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 44;  
`.../common/time_to_collision_within_bound.py`.  
  
## 11. Speed limit compliance  
  
Let $\nu(t) = \max(0, v_t - v_{\text{limit}}(t))$ be the over-speed at frame $t$, and  
$I = \int \nu(t)\,dt$ the violation integral over scenario duration $D$:  
  
$$  
S_{\text{speed}} = \max\!\left(0,\; 1 - \frac{I}{v_{\max}\, D}\right), \qquad v_{\max} = 2.23\,\text{m/s}\ (\approx 5\,\text{mph})  
$$  
  
*Thresholds:* `max_overspeed_value_threshold = 2.23 m/s`, `max_violation_threshold = 1.0`. **Weight = 4.**  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 50, 69;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 45;  
`.../common/speed_limit_compliance.py`.  
  
## 12. Ego progress along the expert's route ratio  
  
Let $P_{\text{ego}}$ and $P_{\text{exp}}$ be the summed per-frame progress of ego  
and expert along the expert route, and $\epsilon = 2\,\text{m}$ (the active
Flow Planner/nuPlan simulation configuration):  
  
$$  
S_{\text{prog}} =  
\begin{cases}  
0 & P_{\text{ego}} < -\epsilon \\[4pt]  
\min\!\left(1,\ \dfrac{\max(P_{\text{ego}}, \epsilon)}{\max(P_{\text{exp}}, \epsilon)}\right) & \text{otherwise}  
\end{cases}  
$$  
  
*Thresholds:* `score_progress_threshold = 2 m`. **Weight = 5.**  
*Source / Proof:* active config `.../low_level/ego_progress_along_expert_route_statistics.yaml`;
the implementation `.../common/ego_progress_along_expert_route.py`. The
`0.1 m` value in `metrics_description.md` is a documentation default, not the
active configuration in this repository.  
  
## 13. Comfort (`ego_is_comfortable`)  
  
Ego is comfortable iff **all** six kinematic quantities stay within bounds over  
the trajectory. Longitudinal jerk, yaw rate, and yaw acceleration are computed by  
finite differencing with a Savitzky–Golay filter (`poly_order = 2`, `window_length = 15`):  
  
$$  
S_{\text{comfort}} = \mathbb{1}\Big[\  
a^{\min}_{\text{lon}} \le a_{\text{lon}} \le a^{\max}_{\text{lon}} \ \wedge\  
|a_{\text{lat}}| \le \bar{a}_{\text{lat}} \ \wedge\  
|j_{\text{lon}}| \le \bar{j}_{\text{lon}} \ \wedge\  
\lVert j \rVert \le \bar{j}_{\text{mag}} \ \wedge\  
|\omega| \le \bar{\omega} \ \wedge\  
|\dot{\omega}| \le \bar{\alpha}  
\ \Big]  
$$  
  
with bounds:  
  
| Quantity | Symbol | Bound |  
| --- | --- | --- |  
| Min longitudinal accel | $a^{\min}_{\text{lon}}$ | $-4.05\ \text{m/s}^2$ |  
| Max longitudinal accel | $a^{\max}_{\text{lon}}$ | $2.40\ \text{m/s}^2$ |  
| Max abs lateral accel | $\bar{a}_{\text{lat}}$ | $4.89\ \text{m/s}^2$ |  
| Max abs longitudinal jerk | $\bar{j}_{\text{lon}}$ | $4.13\ \text{m/s}^3$ |  
| Max jerk magnitude | $\bar{j}_{\text{mag}}$ | $8.37\ \text{m/s}^3$ |  
| Max abs yaw rate | $\bar{\omega}$ | $0.95\ \text{rad/s}$ |  
| Max abs yaw accel | $\bar{\alpha}$ | $1.93\ \text{rad/s}^2$ |  
  
**Weight = 2.**  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 52, 71;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` line 48;  
numeric bounds confirmed in  
`.../common/test/test_ego_is_comfortable.py` lines 22–29;  
Savitzky–Golay derivative computation in  
`nuplan-devkit/nuplan/planning/metrics/utils/state_extractors.py`  
(`extract_ego_jerk`, `extract_ego_yaw_rate`, lines 221–272);  
impl `.../common/ego_is_comfortable.py`, `ego_jerk.py`, `ego_lat_acceleration.py`,  
`ego_lon_acceleration.py`, `ego_lon_jerk.py`, `ego_yaw_acceleration.py`, `ego_yaw_rate.py`.  
  
---  

## 14. Ego lane change (supporting, non-scored metric)

`ego_lane_change` assigns the ego center and footprint corners to lanes/lane
connectors and records route connectivity. It has no direct aggregate score,
but supplies route/corner information to collision, drivable-area, TTC,
speed-limit, and driving-direction metrics.

*Source / Proof:* `.../simulation_closed_loop_nonreactive_agents.yaml` lines
3--19; `.../common/ego_lane_change.py`.
  
# Part III - NuBoard-available Metrics (not enabled by Flow Planner's supplied closed-loop configuration and not part of the score)  
  
## 15. Mean speed  
Average ego speed over the scenario.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` line 56; `.../common/ego_mean_speed.py`.  
  
## 16. Displacement error  
Pointwise L2 distance to expert at all timepoints with `discount_factor = 1`.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 58, 72; `.../common/ego_expert_l2_error.py`.  
  
## 17. Displacement error with yaw  
$$  
e_t = \lVert p_t - \hat{p}_t \rVert_2 + w_\theta\,\left|\operatorname{wrap}_{[-\pi,\pi)}(\theta_t - \hat{\theta}_t)\right|, \qquad w_\theta = 2.5  
$$  
with `discount_factor = 1`.  
*Source / Proof:* `nuplan-devkit/docs/metrics_description.md` lines 60, 73; `.../common/ego_expert_l2_error_with_yaw.py`.  
  
---  
  
# Part IV - Score Aggregation  
  
## Open-loop scenario score (Challenge 1)  
  
Zero if the miss-rate multiplier fails, otherwise the weighted average of the  
within-bound metrics:  
  
$$  
S_{\text{scenario}}^{\text{OL}} = S_{\mathrm{MR}}\cdot  
\frac{1\cdot S_{\mathrm{ADE}} + 1\cdot S_{\mathrm{FDE}} + 2\cdot S_{\mathrm{AHE}} + 2\cdot S_{\mathrm{FHE}}}{1+1+2+2}  
$$  
  
*Weights:* ADE=1, FDE=1, AHE=2, FHE=2; multiplier: miss rate.  
*Source / Proof:* `.../metric_aggregator/open_loop_boxes_weighted_average.yaml` lines 6–15;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` lines 13–19.  
  
## Closed-loop scenario score (Challenges 2 & 3)  
  
Let the multiplier product be  
$M = S_{\text{collision}}\cdot S_{\text{DAC}}\cdot S_{\text{progress}}\cdot S_{\text{DDC}}$,  
and the weighted average:  
  
$$  
W = \frac{5\,S_{\text{prog}} + 5\,S_{\mathrm{TTC}} + 4\,S_{\text{speed}} + 2\,S_{\text{comfort}}}{5+5+4+2}  
$$  
  
$$  
S_{\text{scenario}}^{\text{CL}} = M \cdot W  
$$  
  
Concretely: score is **0** if there is an at-fault collision with a vehicle/VRU,  
multiple object collisions, a drivable-area violation, wrong-way driving $\ge 6$ m, or  
insufficient progress; multiplied by **0.5** for a single object collision or  
wrong-way driving between 2–6 m; otherwise the weighted average.  
  
*Weights:* `ego_progress_along_expert_route=5`, `time_to_collision_within_bound=5`,  
`speed_limit_compliance=4`, `ego_is_comfortable=2`, `default=1`; multipliers:  
`no_ego_at_fault_collisions`, `drivable_area_compliance`, `ego_is_making_progress`,  
`driving_direction_compliance`.  
*Source / Proof:*  
`.../metric_aggregator/closed_loop_nonreactive_agents_weighted_average.yaml` lines 6–19;  
`.../metric_aggregator/closed_loop_reactive_agents_weighted_average.yaml` lines 6–19;  
`nuplan-devkit/docs/nuplan_metrics_aggeregation.md` lines 27–48;  
`nuplan-devkit/nuplan/planning/metrics/aggregator/weighted_average_metric_aggregator.py`.  
  
## Planner final score  
  
Run the planner on $N$ scenarios and average the scenario scores:  
  
$$  
S_{\text{final}} = \frac{1}{N}\sum_{i=1}^{N} S_{\text{scenario},\,i} \in [0, 1]  
$$  
  
*Source / Proof:* `nuplan-devkit/docs/nuplan_metrics_aggeregation.md` lines 54–56.  
  
---  
  
# Part V - Flow Planner Reported Results (nuPlan / InterPlan)  
  
Aggregate closed-loop scores (0–100 scale). NR = non-reactive agents, R = reactive agents.  
  
## Learning-based methods  
| Method | Val14 (NR) | Val14 (R) | Test14-hard (NR) | Test14-hard (R) | Test14 (NR) | Test14 (R) |  
| --- | --- | --- | --- | --- | --- | --- |  
| Flow Planner  | **90.43** | **83.31** | **76.47** | **70.42** | 89.88 | 82.93 |  
  
## Rule-based / Hybrid methods  
| Method | Val14 (NR) | Val14 (R) | Test14-hard (NR) | Test14-hard (R) | Test14 (NR) | Test14 (R) |  
| --- | --- | --- | --- | --- | --- | --- |  
| Flow Planner w/ refine  | 94.31 | 92.38 | 78.64 | 80.25 | 94.79 | 92.40 |  
  
## InterPlan benchmark  
| Method | Overall | Nudge Around | High Traffic Density | Jaywalk |  
| --- | --- | --- | --- | --- |  
| Flow Planner | **61.82** | 72.96 | 67.21 | 43.57 |  
  
*Source / Proof:* `flow-planner/README.md` lines 59–69 (learning-based),  
70–86 (rule-based/hybrid), 90–95 (InterPlan).  
  
---  
  
