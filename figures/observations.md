# Figure and table observations

## Line chart: strikes per year  (`01_line_strikes_per_year`)

Reported strikes rose from 6,024 in 2000 to a peak of 20,147 in 2024, 3.34 times the 2000 level. They dipped in 2020 (11,627, down from 17,351 in 2019) when air traffic collapsed. Part of the rise is better reporting, not only more birds.

## Bar chart: strikes by species group  (`02a_bar_species`)

'Unknown bird' is the largest group at 109,644 strikes (38.36%), so that share of strikes cannot be tied to a species. Among identified groups, songbirds lead (74,258), followed by raptors (24,691).

## Grouped bar chart: damage by phase of flight  (`02b_grouped_bar_phase`)

Most strikes happen on approach (67,545 with known outcome), but the damaging share is highest in the climb and en-route phases where speed is higher. Grouped bars make the raw counts comparable side by side.

## Stacked bar chart: season by outcome  (`02c_stacked_bar_season`)

Fall has the most strikes with a known outcome (63,524). The damaging share differs a lot by season: Summer is lowest (6.36%) and Winter highest (15.41%). Winter has the fewest strikes but the most damaging ones.

## Count plot: time of day  (`03_count_time_of_day`)

Daytime has 94,355 strikes and night 48,711. Birds are active by day, but a large night count shows strikes are not limited to daylight, and night strikes are harder to see and avoid.

## Pie chart: damage level  (`04_pie_damage_level`)

91.13% of strikes with a known outcome caused no damage. Substantial damage (2,827) and destroyed aircraft (64) are rare, yet they make up 76.47% of the reported repair cost.

## Histogram + KDE: height  (`05a_hist_kde_height`)

Height is strongly right-skewed (skewness 2.69 on the raw scale), so we plot log10. Spikes at round numbers (100, 500, 1,000 ft) show pilots report rounded heights. The median is 600.00 ft; most strikes occur below 3,000 ft near the airport.

## Distribution (density) plot: height by outcome  (`05b_density_height_by_outcome`)

Damaging strikes sit higher: 35.03% of them were above 1,000 ft, versus 22.50% of non-damaging strikes. Both densities also have a bump near ground level, so height alone does not separate the classes.

## Pair plot  (`06_pairplot`)

Height, speed and distance from the airport move together (log height and log speed correlate at 0.57): aircraft that are higher are faster and usually farther from the runway. The damaging strikes (orange) overlap the non-damaging ones (grey) in every panel, so no pair of these features separates the classes on its own.

## Correlation heatmap  (`07_correlation_heatmap`)

The strongest pair is HEIGHT and DISTANCE (r = 0.84), then HEIGHT and SPEED (r = 0.70). Only 9.38% of the pairs exceed 0.30 in absolute value, so most predictors carry separate information.

## QQ plots of height  (`08_qq_height`)

Raw height bends far above the line on the right: a heavy right tail, not normal. The log10 version is closer but still departs from the line (Shapiro-Wilk W = 0.96, p < 0.01), so we use log transforms and non-parametric checks.

## Box plot: speed by phase  (`09a_box_speed_phase`)

Speed is set mainly by the phase of flight: the lowest median is 110.00 knots (Landing Roll) and the highest 250.00 (Descent). Within a phase the damaging and non-damaging boxes nearly coincide, so aircraft speed alone does not explain damage; what was struck matters more.

## Violin plot: height by time of day  (`09b_violin_height_time`)

Strikes at night happen much higher (median 1,500.00 ft) than in the day (200.00 ft), which fits night-time migration at altitude. Each violin has a ground-level bump and a long upper tail.

## Area chart: species over time  (`10_area_species_year`)

Unknown birds fall from 71.70% of this chart in 2000 to 37.55% in 2024 while songbirds rise from 10.93% to 37.23%: species identification improved in addition to more reporting.

## Joint plot (scatter)  (`11a_joint_scatter`)

Height and speed move together (r = 0.54 on the log scale): higher strikes happen at higher speed. The marginal histograms show both are right-skewed even after the log transform.

## Joint plot (KDE)  (`11b_joint_kde`)

The KDE shows one dense core (median strike: 700.00 ft at 145.00 knots) and a long arm toward high, fast strikes. The scatter alone hides that density.

## 3D surface plot: damage rate  (`12a_surface_3d`)

The damage rate over the height-speed grid runs from 5.13% to 35.00% and is not monotonic. By speed fifth it is 19.62% for the slowest, falls to 7.18%, then rises to 12.41% for the fastest; by height fifth it rises from 8.24% near the ground to 15.31% and eases at the highest altitudes. Cells with fewer than 30 strikes are filled with the mean.

## Contour plot: damage rate  (`12b_contour`)

The contours bend instead of running straight: damage is most likely at the slow-speed edge and in the fast, mid-to-high region, with a valley at ordinary approach speeds. That interaction means the damage rate cannot be described by one straight-line effect of speed or height.

## Four-panel story  (`13_story_subplots`)

Reports grew 3.34-fold (panel 1), but the share with a known outcome fell from 81.27% to 60.47% (panel 2). The damage rate among known outcomes fell from 15.62% to 5.76% (panel 3), so a model must be validated on a shuffled split, not on the newest years. Panel 4: the damage rate is 28.36% in 'En Route' versus 4.49% in 'Taxi'.

## ACF correlogram  (`14_acf_monthly`)

The ACF is strongly positive at lag 1 (0.84) and peaks again at lag 12 (0.86) while lag 6 is negative (-0.20): strikes follow a yearly cycle (highest in late summer and autumn migration) on top of an upward trend. The slow decay means the series is not stationary until it is differenced.

## Regression fit  (`15_regression_fit`)

The linear model explains 56.24% of the held-out variance in log height. Points fan out around the dashed line, and the horizontal and vertical bands come from pilots reporting rounded heights (100, 500, 1,000 ft), which a linear model cannot reproduce.

## ROC curve  (`16_roc`)

AUC = 0.76 on a stratified, shuffled 20% test set: the model ranks a damaging strike above a non-damaging one about 76% of the time, well above chance (0.50). The dashboard compares KNN, decision tree, Naive Bayes and LDA the same way.

## Confusion matrix  (`17_confusion_matrix`)

Of 938 truly damaging test strikes the model catches 532 (recall 0.57); of the strikes it flags, 0.23 are really damaging (precision). With only about 9% positives, accuracy alone is misleading, so we report recall and precision.

## PCA scree plot  (`18_pca_scree`)

The first component explains 33.95% and the first two 52.87%; 6 of 8 components are needed to reach 90%. The variance is spread over several components, so PCA is useful for visualizing clusters rather than for heavy compression.

## Cluster scatter  (`19_cluster_scatter`)

k-means with k = 5 gives a silhouette of 0.44 on this 15,000-strike sample: moderate separation, with clusters that touch and overlap, as expected for continuous flight measurements. The Gaussian mixture model in the dashboard gives soft, elliptical clusters instead.

## Table 1: summary statistics  (`table_1`)

HEIGHT and SPEED are missing for 51.77% and 70.44% of strikes, so models using them see a subset. Every cost and size variable is strongly right-skewed (skewness well above 1), which is why we log-transform before regression and clustering.

## Table 2: species groups  (`table_2`)

Damage rates run from 1.43% (Bats) to 47.31% (Waterfowl). Large-bodied animals (waterfowl, other mammals, raptors) are the most damaging; small songbirds and bats rarely damage an aircraft.

## Table 3: damage levels  (`table_3`)

Only 8.87% of known outcomes involve damage and most of it is minor; this class imbalance is why we report recall, precision and AUC.

