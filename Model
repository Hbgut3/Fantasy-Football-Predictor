library(dplyr)
library(zoo)
library(glmnet)
library(writexl)

target_week <- 5
Matchup_Data <- NFL_Player_OpponentStats
# Convert relevant columns to numeric
numeric_cols <- c(
  # WR/TE stats
  "Receiving Targets", "Receptions", "Receiving Yards",
  "Receiving Yards After Catch", "Receiving Yards At Catch",
  "Yards Per Reception", "ESPN Widereceiver Rating",
  "20+ Yard Receiving Plays", "Receiving Touchdowns",
  "Rushing Yards", "Rushing Touchdowns",
  "Fumbles", "Fumbles Lost", "DepthChartOrder", "Home_Game",
  "Over_Under", "OpponentPassRank", "OpponentRushRank",
  
  # QB stats
  "Completion Percentage", "ESPN Quarterback Rating", "Interception Percentage",
  "Passing Attempts", "Passing Touchdowns", "Passing Yards", "Passer Rating",
  "Total Offensive Plays", "Yards Per Completion", "Yards Per Pass Attempt",
  "Quarterback Rating", "Rushing Attempts", "Rushing Yards", "Rushing Touchdowns",
  "FantasyPoints", "Total Touchdowns",
  
  # RB-specific stats
  "ESPN RB Rating", "Long Rushing", "20+ Yard Rushing Plays",
  "Rushing 1st downs", "Rushing Fumbles", "Rushing Fumbles Lost",
  "Rushing Yards Per Game", "Stuffs", "Stuff Yards Lost",
  "Two Point Rush", "Two Point Rush Attempts", "Yards Per Rush Attempt",
  "Long Reception", "Receiving First Downs", "Receiving Fumbles",
  "Receiving Fumbles Lost", "Receiving Yards Per Game", 
  "Two Point Receptions", "Two Point Reception Attempts"
)

NFL_Player_Stats <- NFL_Player_Stats %>%
  mutate(across(all_of(numeric_cols), as.numeric))

MatchUp_Col <- c("Home_Game", "Over_Under", "OpponentPassRank", "OpponentRushRank")
NFL_Player_OpponentStats <- NFL_Player_OpponentStats %>%
  mutate(across(all_of(MatchUp_Col), as.numeric))

# --- COMPUTE DYNAMIC WEIGHTS ---
compute_dynamic_weights <- function(df, target_col, n_weeks = 4) {
  df <- df %>% arrange(Week)
  x <- df[[target_col]]
  
  # If not enough data, fallback to equal weights
  if(length(x) < n_weeks) return(rep(1/n_weeks, n_weeks))
  
  # Use last n_weeks for regression
  predictors <- embed(x, n_weeks)
  predictors <- as.data.frame(predictors)
  colnames(predictors) <- paste0("week", n_weeks:1)
  
  # Target is the last value in the embedded window
  target <- predictors[[1]]
  predictors <- predictors[,-1, drop = FALSE]  # remove target column
  
  # Fit regression
  lm_fit <- tryCatch(lm(target ~ ., data = predictors), 
                     error = function(e) NULL)
  
  if(is.null(lm_fit)) {
    # Fallback equal weights
    w <- rep(1/n_weeks, n_weeks)
  } else {
    w <- coef(lm_fit)[-1]  # remove intercept
    w <- w / sum(w)         # normalize
  }
  
  return(w)
}

# --- WEIGHTED ROLLING AVERAGE ---
weighted_roll <- function(x, df_for_weights = NULL, col_name = NULL, player_name = NULL, n_weeks = 4) {
  
  # Compute weights dynamically if data provided
  if(!is.null(df_for_weights) & !is.null(col_name) & !is.null(player_name)) {
    df_player <- df_for_weights %>% filter(Name == player_name) %>% arrange(Week)
    weights <- compute_dynamic_weights(df_player, col_name, n_weeks)
  } else {
    weights <- rep(1/n_weeks, n_weeks)  # fallback equal weights
  }
  
  # Rolling weighted sum
  roll <- rollapply(x, width = n_weeks, partial = TRUE, fill = NA,
                    FUN = function(v) {
                      w <- weights[(length(weights) - length(v) + 1):length(weights)]
                      sum(v * w)
                    })
  return(roll)
}

# --- WR DATA ---
WR_data <- NFL_Player_Stats %>%
  filter(Position == "WR") %>%
  arrange(Name, Week) %>%
  group_by(Name) %>%
  mutate(
    targets_avg2           = weighted_roll(`Receiving Targets`, df_for_weights = ., col_name = "Receiving Targets"),
    rec_yards_avg2         = weighted_roll(`Receiving Yards`, df_for_weights = ., col_name = "Receiving Yards"),
    rec_yards_after_catch2 = weighted_roll(`Receiving Yards After Catch`, df_for_weights = ., col_name = "Receiving Yards After Catch"),
    rec_tds_avg2           = weighted_roll(`Receiving Touchdowns`, df_for_weights = ., col_name = "Receiving Touchdowns"),
    rush_yards_avg2        = weighted_roll(`Rushing Yards`, df_for_weights = ., col_name = "Rushing Yards"),
    rush_tds_avg2          = weighted_roll(`Rushing Touchdowns`, df_for_weights = ., col_name = "Rushing Touchdowns"),
    Depth_Chart            = weighted_roll(DepthChartOrder, df_for_weights = ., col_name = "Depth Chart Order"),
    YardsPerTarget = rec_yards_avg2 / (targets_avg2 + 1),
    TDsPerTarget   = rec_tds_avg2 / (targets_avg2 + 1),
    HighTotalGame = ifelse(Over_Under > 46, 1, 0),
    Adj_Targets  = `Receiving Targets` * (OpponentPassRank / 32)
  ) %>% ungroup()

# WR predictors
predictors <- c("targets_avg2", "rec_yards_avg2", "rec_yards_after_catch2",
                "rec_tds_avg2", "rush_yards_avg2", "rush_tds_avg2", "Depth_Chart",
                "OpponentPassRank", "OpponentRushRank", "Over_Under", "Home_Game", "YardsPerTarget", "TDsPerTarget",
                "HighTotalGame", "Adj_Targets")

WR_data[, predictors] <- lapply(WR_data[, predictors], function(x) { x[is.na(x)] <- 0; x })
# --- Define predictors ---
predictors <- c("targets_avg2", "rec_yards_avg2", "rec_yards_after_catch2",
                "rec_tds_avg2", "rush_yards_avg2", "rush_tds_avg2", 
                "Depth_Chart", "OpponentPassRank", "OpponentRushRank", 
                "Over_Under", "Home_Game", "YardsPerTarget", "TDsPerTarget", "HighTotalGame", "Adj_Targets")

# --- Base predictors only ---
formula_base <- as.formula(paste("FantasyPoints ~", paste(predictors, collapse = " + ")))

# --- Add targeted interactions ---
formula_inter <- as.formula(
  paste("FantasyPoints ~", paste(predictors, collapse = " + "),
        "+ targets_avg2:OpponentPassRank",
        "+ rec_yards_avg2:Over_Under")
)

# --- Model matrices ---
x_base <- model.matrix(formula_base, data = WR_data[, c("FantasyPoints", predictors)])[,-1]
x_inter <- model.matrix(formula_inter, data = WR_data[, c("FantasyPoints", predictors)])[,-1]
y_WR <- WR_data$FantasyPoints

# --- Train/test split ---
set.seed(123)
train_idx <- sample(seq_len(nrow(x_base)), size = 0.8*nrow(x_base))

x_train_base <- x_base[train_idx, ]; x_test_base <- x_base[-train_idx, ]
x_train_inter <- x_inter[train_idx, ]; x_test_inter <- x_inter[-train_idx, ]
y_train <- y_WR[train_idx]; y_test <- y_WR[-train_idx]

# --- Helper: fit ridge + compute R² ---
eval_ridge <- function(x_train, y_train, x_test, y_test) {
  cv_ridge <- cv.glmnet(x_train, y_train, alpha = 0, standardize = TRUE)
  best_lambda_ridge_WR <- cv_ridge$lambda.min
  ridge_model_WR <- glmnet(x_train, y_train, alpha = 0, lambda = best_lambda_ridge_WR)
  
  y_pred_train <- predict(ridge_model_WR, newx = x_train, s = best_lambda_ridge_WR)
  y_pred_test  <- predict(ridge_model_WR, newx = x_test,  s = best_lambda_ridge_WR)
  
  R2_train <- 1 - sum((y_train - y_pred_train)^2) / sum((y_train - mean(y_train))^2)
  R2_test  <- 1 - sum((y_test  - y_pred_test)^2)  / sum((y_test  - mean(y_test))^2)
  
  MAE_train <- mean(abs(y_train - y_pred_train))
  MAE_test  <- mean(abs(y_test - y_pred_test))
  
  RMSE_train <- sqrt(mean((y_train - y_pred_train)^2))
  RMSE_test  <- sqrt(mean((y_test - y_pred_test)^2))
  
  # --- Return results ---
  return(list(
    R2_train = R2_train, R2_test = R2_test,
    MAE_train = MAE_train, MAE_test = MAE_test,
    RMSE_train = RMSE_train, RMSE_test = RMSE_test,
    lambda = best_lambda_ridge_WR,
    model  = ridge_model_WR
  ))
}  # <--- make sure this closing brace exists


# --- Run both models ---
res_base  <- eval_ridge(x_train_base, y_train, x_test_base, y_test)
res_inter <- eval_ridge(x_train_inter, y_train, x_test_inter, y_test)

cat("Base Model -> R² Train:", round(res_base$R2_train, 3), 
    " R² Test:", round(res_base$R2_test, 3),
    " | MAE Train:", round(res_base$MAE_train, 3), 
    " MAE Test:", round(res_base$MAE_test, 3),
    " | RMSE Train:", round(res_base$RMSE_train, 3),
    " RMSE Test:", round(res_base$RMSE_test, 3), "\n")

cat("Interaction Model -> R² Train:", round(res_inter$R2_train, 3), 
    " R² Test:", round(res_inter$R2_test, 3),
    " | MAE Train:", round(res_inter$MAE_train, 3), 
    " MAE Test:", round(res_inter$MAE_test, 3),
    " | RMSE Train:", round(res_inter$RMSE_train, 3),
    " RMSE Test:", round(res_inter$RMSE_test, 3), "\n")


# --- WR Week 3 Projection using Ridge ---
set.seed(123)
cv_ridge <- cv.glmnet(x_train_base, y_train, alpha = 0, standardize = TRUE)
best_lambda_ridge_WR <- cv_ridge$lambda.min
ridge_model_WR <- glmnet(x_train_base, y_train, alpha = 0, lambda = best_lambda_ridge_WR)
y_pred_WR <- predict(ridge_model_WR, newx = x_base, s = best_lambda_ridge_WR)
SST <- sum((y_WR - mean(y_WR))^2)
SSE <- sum((y_WR - y_pred_WR)^2)
R2_WR <- 1 - (SSE / SST)
R2_WR

predictor <- c("targets_avg2", "rec_yards_avg2", "rec_yards_after_catch2",
               "rec_tds_avg2", "rush_yards_avg2", "rush_tds_avg2", "Depth_Chart",
               "YardsPerTarget", "TDsPerTarget", "HighTotalGame", "Adj_Targets")

week_proj_WR <- WR_data %>%
  group_by(Name, Position) %>%
  slice_tail(n = 2) %>%
  summarize(across(all_of(predictor), ~mean(.x, na.rm=TRUE))) %>%
  ungroup() %>%
  mutate(Week = target_week)

week_proj_WR <- week_proj_WR %>%
  left_join(Matchup_Data, by = c("Name"))

week_proj_WR[, predictors] <- lapply(week_proj_WR[, predictors], function(x) { x[is.na(x)] <- 0; x })

# Prepare matrix for prediction
x_pred_WR <- model.matrix(~ . , data = week_proj_WR[, predictors])[,-1]

# Predict using Ridge
week_proj_WR$predicted_fp_ridge <- as.numeric(predict(ridge_model_WR, newx = x_pred_WR, s = best_lambda_ridge_WR))
# --- TE data & rolling averages ---
TE_data <- NFL_Player_Stats %>%
  filter(Position == "TE") %>%
  arrange(Name, Week) %>%
  group_by(Name) %>%
  mutate(
    targets_avg2           = weighted_roll(`Receiving Targets`, df_for_weights = ., col_name = "Receiving Targets"),
    rec_yards_avg2         = weighted_roll(`Receiving Yards`, df_for_weights = ., col_name = "Receiving Yards"),
    rec_yards_after_catch2 = weighted_roll(`Receiving Yards After Catch`, df_for_weights = ., col_name = "Receiving Yards After Catch"),
    rec_tds_avg2           = weighted_roll(`Receiving Touchdowns`, df_for_weights = ., col_name = "Receiving Touchdowns"),
    rush_yards_avg2        = weighted_roll(`Rushing Yards`, df_for_weights = ., col_name = "Rushing Yards"),
    rush_tds_avg2          = weighted_roll(`Rushing Touchdowns`, df_for_weights = ., col_name = "Rushing Touchdowns"),
    Depth_Chart            = weighted_roll(DepthChartOrder, df_for_weights = ., col_name = "Depth Chart Order"),
    YardsPerTarget         = rec_yards_avg2 / (targets_avg2 + 1),
    TDsPerTarget           = rec_tds_avg2 / (targets_avg2 + 1),
    HighTotalGame          = ifelse(Over_Under > 46, 1, 0),
    Adj_Targets            = `Receiving Targets` * (OpponentPassRank / 32)
  ) %>% ungroup()

# --- TE predictors ---
predictors <- c("targets_avg2", "rec_yards_avg2", "rec_yards_after_catch2",
                "rec_tds_avg2", "rush_yards_avg2", "rush_tds_avg2", "Depth_Chart",
                "OpponentPassRank", "OpponentRushRank", "Over_Under", "Home_Game",
                "YardsPerTarget", "TDsPerTarget", "HighTotalGame", "Adj_Targets")

# Replace NAs with 0
TE_data[, predictors] <- lapply(TE_data[, predictors], function(x) { x[is.na(x)] <- 0; x })

# --- Ridge model for TE ---
x_TE <- model.matrix(FantasyPoints ~ ., data = TE_data[, c("FantasyPoints", predictors)])[,-1]
y_TE <- TE_data$FantasyPoints

set.seed(123)
cv_ridge <- cv.glmnet(x_TE, y_TE, alpha = 0, standardize = TRUE)
best_lambda_ridge_TE <- cv_ridge$lambda.min
ridge_model_TE <- glmnet(x_TE, y_TE, alpha = 0, lambda = best_lambda_ridge_TE)

# --- In-sample predictions & R² ---
y_pred_TE <- predict(ridge_model_TE, newx = x_TE, s = best_lambda_ridge_TE)
SST <- sum((y_TE - mean(y_TE))^2)
SSE <- sum((y_TE - y_pred_TE)^2)
R2_TE <- 1 - (SSE / SST)
R2_TE

# --- Coefficients ---
coef(ridge_model_TE, s = best_lambda_ridge_TE)

predictor <- c("targets_avg2", "rec_yards_avg2", "rec_yards_after_catch2",
               "rec_tds_avg2", "rush_yards_avg2", "rush_tds_avg2", "Depth_Chart",
               "YardsPerTarget", "TDsPerTarget", "HighTotalGame", "Adj_Targets")

# --- Week projection for target_week ---
week_proj_TE <- TE_data %>%
  group_by(Name, Position) %>%
  slice_tail(n = 2) %>%
  summarize(across(all_of(predictor), ~mean(.x, na.rm=TRUE))) %>%
  ungroup() %>%
  mutate(Week = target_week) %>%
  left_join(Matchup_Data, by = "Name")

# Ensure predictors numeric & no NAs
week_proj_TE[, predictors] <- lapply(week_proj_TE[, predictors], function(x) { x[is.na(x)] <- 0; x })

# Prediction matrix
x_pred_TE <- model.matrix(~ ., data = week_proj_TE[, predictors])[,-1]

# Predicted fantasy points
week_proj_TE$predicted_fp_ridge <- as.numeric(
  predict(ridge_model_TE, newx = x_pred_TE, s = best_lambda_ridge_TE)
)

# --- RB DATA ---
RB_data <- NFL_Player_Stats %>%
  filter(Position == "RB") %>%
  arrange(Name, Week) %>%
  group_by(Name) %>%
  mutate(
    Rushing_Yards_avg2                = weighted_roll(`Rushing Yards`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Rushing Yards", player_name = Name),
    Rushing_Touchdowns_avg2           = weighted_roll(`Rushing Touchdowns`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Rushing Touchdowns", player_name = Name),
    Rushing_Attempts_avg2             = weighted_roll(`Rushing Attempts`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Rushing Attempts", player_name = Name),
    Yards_Per_Rush_Attempt_avg2       = weighted_roll(`Yards Per Rush Attempt`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Yards Per Rush Attempt", player_name = Name),
    Long_Rushing_avg2                 = weighted_roll(`Long Rushing`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Long Rushing", player_name = Name),
    X20_Plus_Yard_Rushing_Plays_avg2  = weighted_roll(`20+ Yard Rushing Plays`, df_for_weights = NFL_Player_Stats_Copy, col_name = "20+ Yard Rushing Plays", player_name = Name),
    Rushing_1st_downs_avg2            = weighted_roll(`Rushing 1st downs`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Rushing 1st downs", player_name = Name),
    Rushing_Fumbles_avg2              = weighted_roll(`Rushing Fumbles`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Rushing Fumbles", player_name = Name),
    Rushing_Fumbles_Lost_avg2         = weighted_roll(`Rushing Fumbles Lost`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Rushing Fumbles Lost", player_name = Name),
    Receiving_Yards_avg2              = weighted_roll(`Receiving Yards`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Receiving Yards", player_name = Name),
    Receiving_Touchdowns_avg2         = weighted_roll(`Receiving Touchdowns`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Receiving Touchdowns", player_name = Name),
    Receptions_avg2                   = weighted_roll(Receptions, df_for_weights = NFL_Player_Stats_Copy, col_name = "Receptions", player_name = Name),
    Receiving_Yards_Per_Game_avg2     = weighted_roll(`Receiving Yards Per Game`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Receiving Yards Per Game", player_name = Name),
    Two_Point_Rush_avg2               = weighted_roll(`Two Point Rush`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Two Point Rush", player_name = Name),
    Two_Point_Rush_Attempts_avg2      = weighted_roll(`Two Point Rush Attempts`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Two Point Rush Attempts", player_name = Name),
    Long_Reception_avg2               = weighted_roll(`Long Reception`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Long Reception", player_name = Name),
    Receiving_First_Downs_avg2        = weighted_roll(`Receiving First Downs`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Receiving First Downs", player_name = Name),
    Receiving_Fumbles_avg2            = weighted_roll(`Receiving Fumbles`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Receiving Fumbles", player_name = Name),
    Receiving_Fumbles_Lost_avg2       = weighted_roll(`Receiving Fumbles Lost`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Receiving Fumbles Lost", player_name = Name),
    Two_Point_Receptions_avg2         = weighted_roll(`Two Point Receptions`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Two Point Receptions", player_name = Name),
    Two_Point_Reception_Attempts_avg2 = weighted_roll(`Two Point Reception Attempts`, df_for_weights = NFL_Player_Stats_Copy, col_name = "Two Point Reception Attempts", player_name = Name),
    Depth_Chart                       = weighted_roll(DepthChartOrder, df_for_weights = ., col_name = "Depth Chart Order"),
    Adj_Rush_Atm                          = `Rushing Attempts` * (OpponentRushRank / 32)
  ) %>% ungroup()
rb_predictors <- c(
  "Rushing_Yards_avg2", "Rushing_Touchdowns_avg2", "Rushing_Attempts_avg2",
  "Yards_Per_Rush_Attempt_avg2", "Long_Rushing_avg2", "X20_Plus_Yard_Rushing_Plays_avg2",
  "Rushing_1st_downs_avg2", "Rushing_Fumbles_avg2", "Rushing_Fumbles_Lost_avg2",
  "Receiving_Yards_avg2", "Receiving_Touchdowns_avg2", "Receptions_avg2",
  "Receiving_Yards_Per_Game_avg2", "Two_Point_Rush_avg2", "Two_Point_Rush_Attempts_avg2",
  "Long_Reception_avg2", "Receiving_First_Downs_avg2", "Receiving_Fumbles_avg2",
  "Receiving_Fumbles_Lost_avg2", "Two_Point_Receptions_avg2",
  "Two_Point_Reception_Attempts_avg2", "Depth_Chart","OpponentPassRank", "OpponentRushRank", "Over_Under", "Home_Game",
  "Adj_Rush_Atm")

RB_data[, rb_predictors] <- lapply(RB_data[, rb_predictors], function(x) { x[is.na(x)] <- 0; x })

# Ridge model RB
x_RB <- model.matrix(FantasyPoints ~ ., data = RB_data[, c("FantasyPoints", rb_predictors)])[,-1]
y_RB <- RB_data$FantasyPoints
set.seed(123)
cv_ridge <- cv.glmnet(x_RB, y_RB, alpha = 0)
best_lambda_ridge_RB <- cv_ridge$lambda.min
ridge_model_RB <- glmnet(x_RB, y_RB, alpha = 0, lambda = best_lambda_ridge_RB)
y_pred_RB <- predict(ridge_model_RB, newx = x_RB, s = best_lambda_ridge_RB)
SST <- sum((y_RB - mean(y_RB))^2)
SSE <- sum((y_RB - y_pred_RB)^2)
R2_RB <- 1 - (SSE / SST)
R2_RB

#Predict Scores
predictor_rb <- c("Rushing_Yards_avg2", "Rushing_Touchdowns_avg2", "Rushing_Attempts_avg2",
                  "Yards_Per_Rush_Attempt_avg2", "Long_Rushing_avg2", "X20_Plus_Yard_Rushing_Plays_avg2",
                  "Rushing_1st_downs_avg2", "Rushing_Fumbles_avg2", "Rushing_Fumbles_Lost_avg2",
                  "Receiving_Yards_avg2", "Receiving_Touchdowns_avg2", "Receptions_avg2",
                  "Receiving_Yards_Per_Game_avg2", "Two_Point_Rush_avg2", "Two_Point_Rush_Attempts_avg2",
                  "Long_Reception_avg2", "Receiving_First_Downs_avg2", "Receiving_Fumbles_avg2",
                  "Receiving_Fumbles_Lost_avg2", "Two_Point_Receptions_avg2",
                  "Two_Point_Reception_Attempts_avg2", "Depth_Chart", "Adj_Rush_Atm")
week_proj_RB <- RB_data %>%
  group_by(Name, Position) %>%
  slice_tail(n = 2) %>%
  summarize(across(all_of(predictor_rb), ~mean(.x, na.rm=TRUE))) %>%
  ungroup() %>%
  mutate(Week = target_week) %>%
  left_join(Matchup_Data, by = "Name")

# Ensure all predictor columns numeric & no NAs
week_proj_RB[, rb_predictors] <- lapply(week_proj_RB[, rb_predictors], function(x) { x[is.na(x)] <- 0; x })

# Prediction matrix aligned with training
x_pred_RB <- model.matrix(~ ., data = week_proj_RB[, rb_predictors])[,-1]

# Predict fantasy points
week_proj_RB$predicted_fp_ridge <- as.numeric(
  predict(ridge_model_RB, newx = x_pred_RB, s = best_lambda_ridge_RB)
)
#QB Data
QB_data <- NFL_Player_Stats %>%
  filter(Position == "QB") %>%
  arrange(Name, Week) %>%
  group_by(Name) %>%
  mutate(
    Completion_Percentage_avg2   = weighted_roll(`Completion Percentage`, df_for_weights = cur_data(), col_name = "Completion Percentage"),
    ESPN_QB_Rating_avg2          = weighted_roll(`ESPN Quarterback Rating`, df_for_weights = cur_data(), col_name = "ESPN Quarterback Rating"),
    Interception_Percentage_avg2 = weighted_roll(`Interception Percentage`, df_for_weights = cur_data(), col_name = "Interception Percentage"),
    Passing_Attempts_avg2        = weighted_roll(`Passing Attempts`, df_for_weights = cur_data(), col_name = "Passing Attempts"),
    Passing_Touchdowns_avg2      = weighted_roll(`Passing Touchdowns`, df_for_weights = cur_data(), col_name = "Passing Touchdowns"),
    Passing_Yards_avg2           = weighted_roll(`Passing Yards`, df_for_weights = cur_data(), col_name = "Passing Yards"),
    Passer_Rating_avg2           = weighted_roll(`Passer Rating`, df_for_weights = cur_data(), col_name = "Passer Rating"),
    Total_Offensive_Plays_avg2   = weighted_roll(`Total Offensive Plays`, df_for_weights = cur_data(), col_name = "Total Offensive Plays"),
    Yards_per_Completion_avg2    = weighted_roll(`Yards Per Completion`, df_for_weights = cur_data(), col_name = "Yards Per Completion"),
    Yards_per_Pass_Attempt_avg2  = weighted_roll(`Yards Per Pass Attempt`, df_for_weights = cur_data(), col_name = "Yards Per Pass Attempt"),
    Quarterback_Rating_avg2      = weighted_roll(`Quarterback Rating`, df_for_weights = cur_data(), col_name = "Quarterback Rating"),
    Rushing_Attempts_avg2        = weighted_roll(`Rushing Attempts`, df_for_weights = cur_data(), col_name = "Rushing Attempts"),
    Rushing_Yards_avg2           = weighted_roll(`Rushing Yards`, df_for_weights = cur_data(), col_name = "Rushing Yards"),
    Rushing_Touchdowns_avg2      = weighted_roll(`Rushing Touchdowns`, df_for_weights = cur_data(), col_name = "Rushing Touchdowns"),
    Total_Touchdowns_avg2        = weighted_roll(`Total Touchdowns`, df_for_weights = cur_data(), col_name = "Total Touchdowns"),
    Depth_Chart            = weighted_roll(DepthChartOrder, df_for_weights = ., col_name = "Depth Chart Order"),
    Adj_Rush_Atm                 = `Rushing Attempts` * (OpponentPassRank / 32),
    Adj_Pass_Atm                 = `Passing Attempts` * (OpponentPassRank / 32),
    Adj_Yards_Per_Atm            = (Adj_Pass_Atm / `Total Offensive Plays`) * `Yards Per Pass Attempt` ,
    Yards_Per_Play               = (Rushing_Touchdowns_avg2 + Passing_Yards_avg2) / Total_Offensive_Plays_avg2
  ) %>% ungroup()
qb_predictors <- c("Completion_Percentage_avg2", "ESPN_QB_Rating_avg2", "Interception_Percentage_avg2",
                   "Passing_Attempts_avg2", "Passing_Touchdowns_avg2", "Passing_Yards_avg2",
                   "Passer_Rating_avg2", "Total_Offensive_Plays_avg2", "Yards_per_Completion_avg2",
                   "Yards_per_Pass_Attempt_avg2", "Quarterback_Rating_avg2", "Rushing_Attempts_avg2",
                   "Rushing_Yards_avg2", "Rushing_Touchdowns_avg2", "Total_Touchdowns_avg2", "Depth_Chart",
                   "OpponentPassRank", "OpponentRushRank", "Over_Under", "Home_Game", "Adj_Pass_Atm", "Adj_Rush_Atm", "Adj_Yards_Per_Atm",
                   "Yards_Per_Play")

QB_data[, qb_predictors] <- lapply(QB_data[, qb_predictors], function(x) { x[is.na(x)] <- 0; x })

# Ridge model QB
x_QB <- model.matrix(FantasyPoints ~ ., data = QB_data[, c("FantasyPoints", qb_predictors)])[,-1]
y_QB <- QB_data$FantasyPoints
set.seed(123)
cv_ridge <- cv.glmnet(x_QB, y_QB, alpha = 0)
best_lambda_ridge_QB <- cv_ridge$lambda.min
ridge_model_QB <- glmnet(x_QB, y_QB, alpha = 0, lambda = best_lambda_ridge_QB)
y_pred_QB <- predict(ridge_model_QB, newx = x_QB, s = best_lambda_ridge_QB)
SST <- sum((y_QB - mean(y_QB))^2)
SSE <- sum((y_QB - y_pred_QB)^2)
R2_QB <- 1 - (SSE / SST)
R2_QB

predictor_qb <- c("Completion_Percentage_avg2", "ESPN_QB_Rating_avg2", "Interception_Percentage_avg2",
                  "Passing_Attempts_avg2", "Passing_Touchdowns_avg2", "Passing_Yards_avg2",
                  "Passer_Rating_avg2", "Total_Offensive_Plays_avg2", "Yards_per_Completion_avg2",
                  "Yards_per_Pass_Attempt_avg2", "Quarterback_Rating_avg2", "Rushing_Attempts_avg2",
                  "Rushing_Yards_avg2", "Rushing_Touchdowns_avg2", "Total_Touchdowns_avg2", "Depth_Chart",
                  "Adj_Pass_Atm", "Adj_Rush_Atm", "Adj_Yards_Per_Atm",
                  "Yards_Per_Play")
week_proj_QB <- QB_data %>%
  group_by(Name, Position) %>%
  slice_tail(n = 2) %>%
  summarize(across(all_of(predictor_qb), ~mean(.x, na.rm=TRUE))) %>%
  ungroup() %>%
  mutate(Week = target_week) %>%
  left_join(Matchup_Data, by = "Name")

# Ensure all predictor columns numeric & no NAs
week_proj_QB[, qb_predictors] <- lapply(week_proj_QB[, qb_predictors], function(x) { x[is.na(x)] <- 0; x })

# Prediction matrix aligned with training
x_pred_QB <- model.matrix(~ ., data = week_proj_QB[, qb_predictors])[,-1]

# Predict fantasy points
week_proj_QB$predicted_fp_ridge <- as.numeric(
  predict(ridge_model_QB, newx = x_pred_QB, s = best_lambda_ridge_QB)
  )

# --- Prepare position sheets ---
RB_export <- week_proj_RB %>%
  mutate(Position = "RB",
         FantasyPoints = round(predicted_fp_ridge, 2)) %>%
  select(Name, Position, Week, predicted_fp_ridge) %>%
  rename(FantasyPoints = predicted_fp_ridge)

QB_export <- week_proj_QB %>%
  mutate(Position = "QB",
         FantasyPoints = round(predicted_fp_ridge, 2)) %>%
  select(Name, Position, Week, predicted_fp_ridge) %>%
  rename(FantasyPoints = predicted_fp_ridge)

WR_export <- week_proj_WR %>%
  mutate(Position = "WR",
         FantasyPoints = round(predicted_fp_ridge, 2)) %>%
  select(Name, Position, Week, predicted_fp_ridge) %>%
  rename(FantasyPoints = predicted_fp_ridge)

TE_export <- week_proj_TE %>%
  mutate(Position = "TE",
         FantasyPoints = round(predicted_fp_ridge, 2))%>%
  select(Name, Position, Week, predicted_fp_ridge) %>%
  rename(FantasyPoints = predicted_fp_ridge)


# --- Prepare R² sheet ---
R2_export <- data.frame(
  Position = c("RB", "QB", "WR", "TE"),
  R2_Train = c(R2_RB, R2_QB, R2_WR, R2_TE)
)

# --- Write Excel file with multiple sheets ---
write_xlsx(
  list(
    RB = RB_export,
    QB = QB_export,
    WR = WR_export,
    TE = TE_export,
    R2_Summary = R2_export
  ),
  path = "FantasyPoints_Projections.xlsx"
) 
