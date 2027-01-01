# Secondary checks

The four-seed observation in the previous one-dimensional table motivates a separate continuation test. Use the original four observed-input models, freeze the encoder and resume their own transition from its last weights. Reset the optimizer and reuse the replacement windows, schedule, and step-nine readout procedure. This addresses whether fresh random weights are necessary for recovery. It cannot distinguish target drift from additional optimization or a learning-rate restart.

The following analyses were added after the main protocol was recorded and computation was under way. They leave the primary analysis unchanged.

* Fit the Push-T classifier and its standardization on step-four forecasts from all 3,600 fitting windows used for step eight. Freeze both and apply to step four and step eight on the same 7,200 new test windows. Use the observed-input replacement with each of the four encoder origins. The label changes with the horizon.
* Evaluate both the previous and the new full-gradient DINOv2 pairs on both 800-episode samples. This separates changes in seeds from changes in starts. All models use the same original readout split. Do not merge the two model cohorts in the primary comparison.

After inspecting the paired results, we also compared the forecast-minus-endpoint gain D between gradient rules. For each replacement, subtract D under detachment from D with full gradients, preserving the same seeds and episodes within all eight terms. This exploratory contrast appears as excess_interaction in results/rgb_contrasts.csv. It measures how the difference in the two gains changes, without testing whether the underlying representations contain equal information.
