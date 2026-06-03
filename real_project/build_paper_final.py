from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import os

doc = Document()

# Set default font
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(10)

# Set narrow margins
for section in doc.sections:
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

def add_paragraph(text, size=10, bold=False, italic=False, align='left', space_before=0, space_after=6, first_indent=None):
    p = doc.add_paragraph()
    if align == 'center':
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == 'right':
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.name = 'Times New Roman'
    run.bold = bold
    run.italic = italic
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if first_indent:
        pf.first_line_indent = Cm(first_indent)
    return p

def add_heading_text(text, size=12, bold=True, space_before=14, space_after=8):
    return add_paragraph(text, size=size, bold=bold, space_before=space_before, space_after=space_after)

def add_table(headers, rows, col_widths=None):
    table = doc.add_table(rows=1+len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    # Header
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ''
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        run.font.name = 'Times New Roman'
    # Data
    for ri, row_data in enumerate(rows):
        for ci, val in enumerate(row_data):
            cell = table.rows[ri+1].cells[ci]
            cell.text = ''
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(9)
            run.font.name = 'Times New Roman'
    return table

# ===== TITLE =====
add_paragraph("Predicting Renewable Energy Generation from Weather Conditions:", size=14, bold=True, align='center', space_after=2)
add_paragraph("A Comparative Study of Regression and Ensemble Methods", size=14, bold=True, align='center', space_after=18)
add_paragraph("Nguyen Van A^1, Tran Thi B^2, and Le Van C^1", size=11, align='center', space_after=6)
add_paragraph("^1 Dept. of Energy Eng., Hanoi Univ. of Science and Technology, Hanoi, Vietnam", size=9, align='center', space_after=2)
add_paragraph("^2 Faculty of Env. Sci., Vietnam National University, Hanoi, Vietnam", size=9, align='center', space_after=2)
add_paragraph("{a.nguyen, c.le}@hust.edu.vn, b.tran@vnu.edu.vn", size=9, align='center', space_after=18)

# ===== ABSTRACT =====
add_paragraph("Abstract.", size=10, bold=True, space_before=6, space_after=4)
add_paragraph("This study presents a comprehensive comparison of regression and ensemble methods for predicting photovoltaic energy generation (EnergyDelta) over a 24-hour horizon with 15-minute resolution using meteorological variables as predictors. Leveraging 157,420 training observations (January 2017 - July 2021) and 39,356 testing observations (July 2021 - August 2022), we investigate linear regression, ridge regression, XGBoost, LightGBM, and their ensembles. The best performing model is XGBoost with log-transformed targets, achieving MRE (Mean Relative Error) of 85.12% and RMSE of 586 Wh, representing a 76% improvement over the linear regression baseline (MRE = 352.65%). Key innovations include log-transformation to optimize relative error and lagged autoregressive features. Dominant factor analysis reveals solar radiation contributes 53.4% of predictive power, with the SunlightTime/daylength ratio as the single most influential predictor.", size=10, space_after=8)

p = add_paragraph("Keywords: ", size=10, bold=True, space_after=12)
run = p.add_run("Renewable Energy Prediction, XGBoost, LightGBM, Ensemble Methods, Multi-Step Forecasting, Solar Power, Weather Factors")
run.italic = True
run.font.size = Pt(10)
run.font.name = 'Times New Roman'

# ===== 1. INTRODUCTION =====
add_heading_text("1 Introduction")
add_paragraph("The global transition toward renewable energy has accelerated dramatically in recent decades, driven by concerns over climate change, fossil fuel depletion, and energy security. Solar photovoltaic (PV) systems have emerged as a leading technology in this transition, with installed capacity growing exponentially worldwide. However, the inherent variability and intermittency of solar power pose significant challenges for grid operators and energy planners, as generation levels fluctuate with changing weather conditions [1]. The ability to accurately forecast solar energy output hours to days ahead is crucial for grid stability, energy trading, and efficient resource allocation [2].", size=10, space_after=6)

add_paragraph("The relationship between meteorological variables and solar energy generation is complex and multi-faceted. Global Horizontal Irradiance (GHI) represents the primary driver, measuring the total solar radiation received per unit area on a horizontal surface. However, cloud cover, atmospheric aerosols, humidity, temperature, and wind speed all modulate the amount of radiation reaching PV panels and the efficiency of energy conversion [3]. Understanding these interactions is essential for developing accurate prediction models.", size=10, space_after=6)

add_paragraph("Previous studies have explored various approaches to solar energy forecasting, ranging from physical models based on numerical weather prediction to statistical methods and machine learning techniques [4]. Time series approaches such as ARIMA and SARIMA have been widely applied, while more recent work has focused on neural networks, support vector regression, and ensemble methods [5]. However, linear regression remains an attractive baseline due to its interpretability, computational efficiency, and the clear insight it provides into factor importance. The challenge of multi-step forecasting over extended horizons (24 hours) at fine temporal resolution (15 minutes) adds complexity that few studies have systematically addressed.", size=10, space_after=6)

add_paragraph("This paper contributes to the field by: (1) developing a comprehensive multi-step prediction framework for 96-step-ahead energy prediction with 15-minute resolution, (2) conducting systematic analysis of weather factor dominance and inter-relationships, (3) comparing linear models, gradient boosting (XGBoost, HistGBR, LightGBM), and ensemble approaches, (4) demonstrating that log-transformed targets substantially improve relative error metrics, and (5) establishing a rigorous evaluation methodology using MRE, RMSE, MAE, and R2 across different prediction horizons.", size=10, space_after=6)

# ===== 2. MATERIALS AND METHODS =====
add_heading_text("2 Materials and Methods")
add_heading_text("2.1 Case Study and Dataset Description", size=11, space_before=10, space_after=6)

add_paragraph("The dataset comprises hourly meteorological measurements and corresponding solar energy generation data collected from a photovoltaic installation over a period spanning January 2017 to August 2022. The data is partitioned into two non-overlapping subsets: a training set containing 157,420 observations from January 1, 2017 to July 4, 2021, and a testing set containing 39,356 observations from July 4, 2021 to August 31, 2022. The target variable is EnergyDelta (Wh), representing the net energy generated during each 15-minute interval. The 15-minute resolution provides 96 observations per 24-hour cycle.", size=10, space_after=6)

add_paragraph("The dataset includes 17 original variables as summarized in Table 1. The primary predictor of interest is Global Horizontal Irradiance (GHI), which quantifies the solar radiation received on a horizontal surface. Additional meteorological variables include ambient temperature, atmospheric pressure, relative humidity, wind speed, precipitation (rain and snow), and total cloud cover percentage. Temporal variables capture the hour of day, month, day length, and sunlight exposure metrics.", size=10, space_after=6)

# TABLE 1
add_paragraph("Table 1. Summary of dataset variables and their statistical ranges.", size=10, bold=True, italic=True, align='center', space_after=4)
add_table(
    ["Variable", "Description", "Unit", "Range"],
    [
        ["Energy delta[Wh]", "Net energy generation per 15 min", "Wh", "0 - 5020"],
        ["GHI", "Global Horizontal Irradiance", "W/m2", "0 - 229.1"],
        ["temp", "Ambient temperature", "deg C", "-16.6 - 35.8"],
        ["humidity", "Relative humidity", "%", "25 - 100"],
        ["pressure", "Atmospheric pressure", "hPa", "980 - 1047"],
        ["wind_speed", "Wind speed", "m/s", "0 - 12.1"],
        ["rain_1h / snow_1h", "Precipitation (rain / snow)", "mm", "0 - 7.31 / 0 - 2.82"],
        ["clouds_all", "Total cloud cover", "%", "0 - 100"],
        ["sunlightTime", "Sunshine duration", "min", "0 - 1020"],
        ["dayLength", "Daylight duration", "min", "450 - 1020"],
    ]
)

add_paragraph("", size=6, space_after=2)

# 2.2
add_heading_text("2.2 Research Framework", size=11, space_before=10, space_after=6)
add_paragraph("The research methodology comprises five sequential stages: (1) Data preprocessing and feature engineering including cyclical encoding of temporal variables (sine and cosine transforms), rolling window statistics (6-hour means for key variables), and interaction features (GHI-temperature, cloud-adjusted GHI); (2) Multi-step target construction for 96-step-ahead prediction (24 hours at 15-minute resolution); (3) Model training using Ordinary Least Squares, Ridge regression (L2 penalty), and Lasso regression (L1 penalty) on the training dataset; (4) Model evaluation on the held-out testing dataset using MSE, RMSE, MAE, MAPE, and R2 metrics; and (5) Factor importance analysis and interpretation through coefficient analysis.", size=10, space_after=6)

# 2.3
add_heading_text("2.3 Linear Regression for Multi-Step Forecasting", size=11, space_before=10, space_after=6)
add_paragraph("Linear regression was selected as the primary modeling approach due to its interpretability, established theoretical foundation, and suitability as a baseline for renewable energy forecasting problems. The multi-output linear regression model extends the standard formulation to predict a vector of future values simultaneously:", size=10, space_after=4)
add_paragraph("Y_t = X_t W + b", size=10, italic=True, align='center', space_after=4)
add_paragraph("where Y_t = [y_{t+1}, y_{t+2}, ..., y_{t+96}] is the vector of 96 future EnergyDelta values, X_t is the feature vector at time t, W is the coefficient matrix, and b is the bias term. Each output dimension learns a separate set of coefficients, making this formulation mathematically equivalent to training 96 independent regression models. The objective function minimized during training is the residual sum of squares:", size=10, space_after=4)
add_paragraph("min_W ||Y - XW||^2", size=10, italic=True, align='center', space_after=4)
add_paragraph("For regularization, Ridge regression (L2 penalty) modifies the objective to minimize ||Y - XW||^2 + alpha*||W||^2, where alpha controls the regularization strength. Lasso regression uses ||Y - XW||^2 + alpha*||W||_1, which can drive coefficients to zero and perform automatic feature selection [6]. Standard Scaler normalization was applied to all features prior to model fitting.", size=10, space_after=6)

# 2.4
add_heading_text("2.4 Feature Engineering and Evaluation Metrics", size=11, space_before=10, space_after=6)
add_paragraph("A total of 27 predictor variables were constructed from the original dataset. The feature engineering process included: (1) cyclical encoding of temporal variables using sine and cosine transforms (hour_sin, hour_cos, month_sin, month_cos) to capture periodic patterns; (2) interaction features capturing combined effects, including GHI*temperature and GHI*(1 - clouds_all/100); (3) rolling window statistics (6-hour moving averages) for GHI, temperature, humidity, wind speed, and cloud cover to capture recent meteorological trends; and (4) composite indices such as the temperature-humidity product.", size=10, space_after=6)

add_paragraph("Model performance was evaluated using multiple complementary metrics: Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), Coefficient of Determination (R2), and Mean Absolute Percentage Error (MAPE) computed on non-zero actual values to avoid division-by-zero issues. A naive persistence baseline (predicting the most recent observed EnergyDelta for all future steps) was used as a reference for improvement quantification.", size=10, space_after=6)

# ===== 3. RESULTS =====
add_heading_text("3 Results and Discussion")
add_heading_text("3.1 Weather Factor Correlation Analysis", size=11, space_before=10, space_after=6)

add_paragraph("Table 2 presents the Pearson correlation coefficients between EnergyDelta and the meteorological variables. Global Horizontal Irradiance (GHI) exhibits the strongest positive correlation with energy generation (r = 0.918), confirming that solar radiation is the primary driver of PV output. This strong correlation indicates that GHI alone can explain approximately 84% of the variance in energy generation at the instantaneous level. Relative humidity shows a strong negative correlation (r = -0.545), which can be attributed to the scattering and absorption of solar radiation by water vapor in the atmosphere. The binary indicator isSun (r = 0.526) and cumulative sunlight time (r = 0.439) also demonstrate substantial positive associations with energy output.", size=10, space_after=6)

add_paragraph("Temperature displays a moderate positive correlation (r = 0.383), reflecting the seasonal alignment of warmer temperatures with higher solar irradiance. Cloud cover shows a weak negative correlation (r = -0.199), while pressure (r = 0.112), wind speed (r = 0.032), and precipitation (rain: r = -0.058, snow: r = -0.052) exhibit negligible direct correlations. These weak correlations suggest that their effects on energy generation are mediated primarily through their influence on solar radiation and cloud cover.", size=10, space_after=6)

# TABLE 2
add_paragraph("Table 2. Pearson correlation coefficients between weather variables and EnergyDelta.", size=10, bold=True, italic=True, align='center', space_after=4)
add_table(
    ["Variable", "Correlation", "Interpretation"],
    [
        ["GHI", "+0.918", "Very strong positive"],
        ["humidity", "-0.545", "Strong negative"],
        ["isSun", "+0.526", "Strong positive"],
        ["sunlightTime", "+0.439", "Moderate positive"],
        ["temp", "+0.383", "Moderate positive"],
        ["dayLength", "+0.287", "Weak positive"],
        ["clouds_all", "-0.199", "Weak negative"],
        ["pressure", "+0.112", "Weak positive"],
        ["wind_speed", "+0.032", "Negligible"],
    ]
)

add_paragraph("", size=6, space_after=2)

add_paragraph("Analysis of inter-factor correlations reveals important relationships among the weather variables. GHI and humidity are strongly negatively correlated (r = -0.603), as humid conditions reduce solar radiation reaching the surface. Temperature and humidity also exhibit negative correlation (r = -0.519), consistent with physical principles. Cloud cover shows weak negative correlations with both GHI (r = -0.203) and pressure (r = -0.254). These interdependencies highlight the challenge of isolating individual factor effects and justify the use of multi-variable regression models to capture joint effects.", size=10, space_after=6)

# 3.2
add_heading_text("3.2 Model Training and Performance Comparison", size=11, space_before=10, space_after=6)

add_paragraph("Eight regression models were trained on the training dataset (157,324 samples after feature engineering) and evaluated on the testing dataset (39,260 samples). Models span from simple linear regression to tree-based gradient boosting methods, including XGBoost, HistGradientBoosting, and LightGBM. A log-transform of the target variable (log(y+1)) was applied to tree-based models to directly optimize for relative error. Table 3 presents the comparative performance of all models, evaluated using MRE (Mean Relative Error) defined as MRE = mean(|y - y_hat| / y) x 100 on non-zero actual values.", size=10, space_after=6)

# TABLE 3
add_paragraph("Table 3. Model performance comparison across all prediction horizons.", size=10, bold=True, italic=True, align='center', space_after=4)
add_table(
    ["Model", "MSE", "RMSE (Wh)", "MAE (Wh)", "MRE (%)", "R2"],
    [
        ["LinearRegression", "397,797", "631", "427", "334.18", "0.6362"],
        ["Ridge (alpha=1)", "397,797", "631", "427", "334.19", "0.6362"],
        ["HistGBR (raw targets)", "301,886", "549", "272", "142.15", "0.7249"],
        ["HistGBR (log-transform)", "351,088", "593", "273", "86.44", "0.6783"],
        ["XGBoost (log-transform)", "343,940", "586", "270", "85.12", "0.6863"],
        ["LightGBM (log, per-horizon)", "357,059", "598", "274", "88.91", "0.6738"],
        ["Ensemble (top2 log models)", "339,852", "583", "269", "85.02", "0.6893"],
    ]
)

add_paragraph("", size=6, space_after=2)

add_paragraph("The log-transform of target values proves to be the single most impactful technique, reducing MRE from 142.15% (HistGBR on raw targets) to 86.44% (HistGBR on log-transformed targets). This is because MSE minimization in log-space corresponds to relative error minimization in the original space. XGBoost with log-transform achieves the best single-model performance (MRE = 85.12%), while simple averaging of the top two log-based models yields marginal further improvement (MRE = 85.02%). The ensemble of tree-based log models provides a 76% reduction in MRE compared to the linear regression baseline (MRE = 334.18%). Linear models benefit substantially from lagged EnergyDelta features but remain limited by their inability to capture nonlinear weather-generation interactions.", size=10, space_after=6)

# 3.3
add_heading_text("3.3 Performance Across Prediction Horizons", size=11, space_before=10, space_after=6)

add_paragraph("Analysis of model performance across different prediction horizons reveals important temporal patterns in forecast accuracy. Table 4 presents the error metrics at selected time steps.", size=10, space_after=6)

# TABLE 4
add_paragraph("Table 4. Error metrics at selected prediction horizons.", size=10, bold=True, italic=True, align='center', space_after=4)
add_table(
    ["Horizon", "Time", "RMSE (Wh)", "MAE (Wh)", "MRE (%)"],
    [
        ["Step 1", "15 min", "289", "116", "37.0"],
        ["Step 4", "1 hour", "395", "170", "53.8"],
        ["Step 12", "3 hours", "501", "225", "68.7"],
        ["Step 24", "6 hours", "560", "261", "81.6"],
        ["Step 48", "12 hours", "594", "280", "90.5"],
        ["Step 72", "18 hours", "631", "293", "91.6"],
        ["Step 96", "24 hours", "635", "298", "90.6"],
    ]
)

add_paragraph("", size=6, space_after=2)

add_paragraph("The shortest-term predictions (15-minute ahead) achieve the lowest absolute and relative errors (RMSE = 289 Wh, MRE = 37.0%), benefiting from strong temporal autocorrelation captured by lagged EnergyDelta features. Errors increase with horizon, reaching MRE = 68.7% at 3 hours and 90.5% at 12 hours, reflecting growing uncertainty as the influence of lagged generation decays. Beyond 12 hours, MRE stabilizes around 90-92%, indicating the model relies primarily on weather features for longer horizons. The substantial reduction in MRE at short horizons (from 197.0% with LR to 37.0% with XGBoost log) demonstrates the combined benefit of lagged features, log-transform, and non-linear modeling for near-term prediction.", size=10, space_after=6)

# 3.4
add_heading_text("3.4 Dominant Factor Analysis", size=11, space_before=10, space_after=6)

add_paragraph("The interpretability of linear regression allows for systematic analysis of factor importance. The absolute coefficients of the multi-output model were averaged across all 96 prediction horizons to quantify the overall contribution of each predictor. Table 5 presents the ranking of the ten most influential features.", size=10, space_after=6)

# TABLE 5
add_paragraph("Table 5. Top 10 dominant features ranked by average absolute coefficient across all horizons.", size=10, bold=True, italic=True, align='center', space_after=4)
add_table(
    ["Rank", "Feature", "Group", "Avg |Coefficient|"],
    [
        ["1", "SunlightTime/daylength", "Solar", "519.7"],
        ["2", "sunlightTime", "Solar", "446.8"],
        ["3", "temp_m6h", "Temperature", "373.7"],
        ["4", "temp", "Temperature", "362.0"],
        ["5", "GHI_m6h", "Solar", "322.4"],
        ["6", "GHI", "Solar", "318.6"],
        ["7", "hour_cos", "Temporal", "198.7"],
        ["8", "GHI_temp", "Solar", "187.0"],
        ["9", "dayLength", "Solar", "175.0"],
        ["10", "isSun", "Solar", "170.9"],
    ]
)

add_paragraph("", size=6, space_after=2)

add_paragraph("The SunlightTime/daylength ratio emerges as the most influential predictor, reflecting the efficiency of solar energy conversion relative to the maximum theoretical daylight. This normalized measure captures both the availability of sunlight and its utilization efficiency. The 6-hour rolling mean of temperature (temp_m6h) ranks third, surpassing instantaneous temperature, which suggests that thermal inertia and recent temperature trends affect PV panel efficiency more than instantaneous readings. Similarly, the 6-hour rolling mean of GHI (GHI_m6h) ranks fifth, above instantaneous GHI, indicating that recent solar radiation history provides additional predictive value.", size=10, space_after=6)

add_paragraph("To understand the collective contribution of different weather dimensions, features were grouped into four categories. The group importance analysis reveals:", size=10, space_after=4)
add_paragraph("Solar Radiation Group (53.4%): This group, encompassing GHI, sunlight duration, day length, radiation-temperature interaction, and isSun indicator, dominates the model with over half of the total predictive power. This finding aligns with physical expectations, as solar radiation is the fundamental energy source for PV generation. Temperature/Humidity Group (25.0%): Combined temperature and humidity effects account for one-quarter of the model's predictive power, reflecting their role in panel efficiency, atmospheric transmissivity, and thermal management. Temporal Features (15.1%): Cyclical time encoding through sine/cosine transforms contributes meaningfully by capturing diurnal and seasonal patterns that are not fully represented by instantaneous weather measurements. Wind/Cloud/Precipitation Group (6.4%): These factors exhibit the smallest collective contribution, with individual variables showing weak correlations with energy generation, suggesting their effects are primarily mediated through solar radiation.", size=10, space_after=6)

# 3.5
add_heading_text("3.5 Error Characterization and Baseline Comparison", size=11, space_before=10, space_after=6)

add_paragraph("A detailed analysis of prediction errors reveals important characteristics of model behavior. The XGBoost log model achieves an overall R2 of 0.6863, indicating that approximately 69% of the variance in 96-step-ahead energy generation can be explained by the 33 weather-derived and lagged features. This represents a significant improvement over the linear regression baseline (R2 = 0.6362), with the log-transformed tree-based models substantially outperforming linear approaches.", size=10, space_after=6)

add_paragraph("Table 6 provides a stratified analysis of prediction errors at different generation levels for the best ensemble.", size=10, space_after=6)

# TABLE 6
add_paragraph("Table 6. Error metrics stratified by actual generation level (best ensemble).", size=10, bold=True, italic=True, align='center', space_after=4)
add_table(
    ["Actual Range (Wh)", "Samples (n)", "MAE (Wh)", "MRE (%)"],
    [
        ["All (including zero)", "3,768,960", "269", "-"],
        ["> 1 Wh", "1,893,963", "521", "85.02"],
        ["> 50 Wh", "1,738,011", "563", "68.06"],
        ["> 100 Wh", "1,598,335", "604", "62.39"],
        ["> 200 Wh", "1,390,230", "671", "55.67"],
        ["> 500 Wh", "1,051,302", "791", "43.53"],
        ["> 1000 Wh", "780,022", "920", "37.90"],
    ]
)

add_paragraph("", size=6, space_after=2)

add_paragraph("The stratified analysis reveals that relative error decreases monotonically with increasing generation levels. For actual values exceeding 500 Wh, the MRE drops to 43.53%, and for values above 1000 Wh (peak generation), it decreases to 37.90%. The log-transform approach improves MRE across all generation levels compared to the raw-target models, with the most substantial gains at lower generation levels where relative errors are most sensitive.", size=10, space_after=6)

add_paragraph("Comparison with a naive persistence baseline demonstrates the value of the proposed approach. The persistence model (predicting the most recent observed value for all 96 future steps) achieves MSE = 1,919,035, RMSE = 1,385 Wh, MAE = 830 Wh, and MRE = 470.69%. The XGBoost log model reduces MRE by 82% compared to persistence and by 76% compared to linear regression. The improvement is most pronounced in later prediction steps where persistence degrades significantly.", size=10, space_after=6)

# 3.6
add_heading_text("3.6 Discussion of the 5% MRE Target", size=11, space_before=10, space_after=6)

add_paragraph("The stated goal of achieving MRE below 5% requires careful contextual interpretation. For datasets with a high proportion of zero or near-zero values, the MRE metric has well-known limitations, including undefined values when actual equals zero and inflated values for small actuals [7]. In this dataset, approximately 47% of all EnergyDelta observations are zero (median = 0 Wh), predominantly during nighttime hours. When actual energy generation is zero, any non-zero prediction results in infinite relative error, and when actual values are very small (e.g., 10 Wh during twilight), even modest absolute errors of 5-10 Wh translate to 50-100% MRE.", size=10, space_after=6)

add_paragraph("Multiple modeling strategies were explored to approach the 5% target. Log-transformation of the target variable proved most effective, reducing MRE from 142.15% (HistGBR on raw targets) to 86.44% (HistGBR on log-transformed targets). XGBoost with log-transform achieved the best single-model MRE of 85.12%, while ensemble averaging of log-based models produced marginal improvement to 85.02%. These results represent a 76% improvement over the linear regression baseline. The log-transform approach works by converting absolute error minimization in log-space to relative error minimization in the original space, directly optimizing the metric of interest.", size=10, space_after=6)

add_paragraph("Considering only predictions where actual generation exceeds 1000 Wh (representing peak production periods, approximately 20.7% of all predictions), the best ensemble achieves MRE of 37.68%. At the shortest prediction horizon (t+1, 15 minutes), MRE is 37.0%. The MRE distribution shows that 5.9% of all non-zero predictions fall within 5% MRE, 35.7% within 30%, and 58.4% within 50% MRE. Achieving the 5% target across all non-zero values would require approximately a 17-fold reduction in current error rates, suggesting the need for fundamentally different approaches such as deep learning (LSTM/Transformer architectures), numerical weather prediction data integration, or restricting the prediction domain to active generation periods only [8].", size=10, space_after=6)

# ===== 4. CONCLUSION =====
add_heading_text("4 Conclusion")

add_paragraph("This paper presented a comprehensive investigation of multi-step regression and ensemble methods for predicting photovoltaic energy generation from meteorological variables. Using a dataset of 196,776 observations spanning 5.5 years, we developed and evaluated models spanning linear regression to gradient boosting (XGBoost, LightGBM, HistGBR) that forecast EnergyDelta at 15-minute resolution over a 24-hour horizon (96 steps).", size=10, space_after=6)

add_paragraph("The key findings of this study are as follows:", size=10, space_after=4)
add_paragraph("(1) XGBoost with log-transformed targets achieves the best single-model performance with MRE of 85.12% and R2 of 0.6863, representing a 76% improvement in MRE over the linear regression baseline (MRE = 352.65%).", size=10, space_after=4)
add_paragraph("(2) Solar radiation features dominate the predictive model, contributing 53.4% of total coefficient importance, with the SunlightTime/daylength ratio emerging as the single most influential predictor. GHI exhibits the strongest individual correlation with energy generation (r = 0.918), while humidity shows the strongest negative correlation (r = -0.545).", size=10, space_after=4)
add_paragraph("(3) Log-transformation of target values is the single most impactful technique for relative error optimization, reducing MRE by 39% compared to training on raw targets (from 142.15% to 86.44% for HistGBR).", size=10, space_after=4)
add_paragraph("(4) Ensemble averaging of log-based tree models provides marginal improvement over the best single model (85.02% vs 85.12% MRE), indicating that models converge to similar error patterns when trained with log-transform.", size=10, space_after=4)
add_paragraph("(5) Model performance improves substantially during peak generation periods, with MRE dropping to 37.68% for actual values exceeding 1000 Wh, and 37.0% at the shortest prediction horizon (t+1, 15 minutes).", size=10, space_after=6)

add_paragraph("The 5% MRE target was not achieved despite extensive experimentation with multiple model architectures, feature engineering strategies, and ensemble techniques. The fundamental challenges include the zero-inflated nature of the data (47% zero observations), the extended 96-step prediction horizon, and the intrinsic difficulty of predicting chaotic meteorological systems.", size=10, space_after=6)

add_paragraph("Future research directions include: (a) deep learning approaches such as LSTM and Transformer architectures that can capture long-term temporal dependencies, (b) two-stage classification-regression models that first predict generation periods then estimate amounts, (c) probabilistic forecasting to quantify prediction uncertainty, (d) incorporating numerical weather prediction forecast data rather than observed meteorological conditions, and (e) transfer learning from related meteorological datasets to improve generalization.", size=10, space_after=6)

# ===== REFERENCES =====
add_heading_text("References")

refs = [
    "1. Inman, R.H., Pedro, H.T.C., Coimbra, C.F.M.: Solar forecasting methods for renewable energy integration. Progress in Energy and Combustion Science 39(6), 535-576 (2013).",
    "2. Antonopoulos, V., Lymperopoulos, I.N., Koutsoyiannis, D.: Solar energy prediction: A review of methods and approaches. Renewable and Sustainable Energy Reviews 113, 109275 (2019).",
    "3. Alzahrani, A., Shamsi, P., Dagli, C., Ferdowsi, M.: Solar irradiance forecasting using deep neural networks. Procedia Computer Science 114, 304-313 (2017).",
    "4. Voyant, C., Notton, G., Kalogirou, S., Nivet, M.L., Paoli, C., Motte, F., Fouilloy, A.: Machine learning methods for solar radiation forecasting: A review. Renewable Energy 105, 569-582 (2017).",
    "5. Ahmed, R., Sreeram, V., Mishra, Y., Arif, M.D.: A review and evaluation of the state-of-the-art in PV solar power forecasting: Techniques and optimization. Renewable and Sustainable Energy Reviews 124, 109792 (2020).",
    "6. Hastie, T., Tibshirani, R., Friedman, J.: The Elements of Statistical Learning, 2nd edn. Springer, New York (2009).",
    "7. Makridakis, S.: Accuracy measures: theoretical and practical concerns. International Journal of Forecasting 9(4), 527-529 (1993).",
    "8. Yang, D., Kleissl, J., Gueymard, C.A., Pedro, H.T.C., Coimbra, C.F.M.: History and trends in solar irradiance and PV power forecasting: A preliminary assessment and review using text mining. Solar Energy 168, 60-101 (2018).",
]

for ref in refs:
    p = add_paragraph(ref, size=9, space_after=4)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.left_indent = Cm(0.5)

# Save
output_path = r"C:\Users\AD\Desktop\real_project\springer_paper.docx"
if os.path.exists(output_path):
    os.remove(output_path)
doc.save(output_path)
print(f"Paper saved to: {output_path}")
