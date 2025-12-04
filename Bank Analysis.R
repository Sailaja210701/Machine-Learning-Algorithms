##############################################################
# Dataset: Bank Marketing (telemarketing campaign data from a Portuguese bank).
# File (local path provided by user): 
# C:\Users\User1\Documents\R Studio\21.11\Bank.xlsx
#
##############################################################

########## STEP 1: SETUP ##########
# Load core libraries (install any missing packages first)

library(tidyverse)
library(readxl)
library(caret)
library(recipes)
library(themis)
library(glmnet)       # not used by default, but kept for familiarity
library(randomForest) # not used by default, kept for completeness
library(e1071)        # not used by default
library(pROC)
library(vip)
library(doParallel)
library(reshape2)
library(ggplot2)
library(gridExtra)

# Reproducibility
set.seed(42)

# Optional: enable parallel processing to speed up model training later
num_cores <- parallel::detectCores() - 1
num_cores <- ifelse(num_cores < 1, 1, num_cores)
cl <- makePSOCKcluster(num_cores)
registerDoParallel(cl)
cat("STEP 1 complete: libraries loaded; parallel backend registered with", num_cores, "workers.\n\n")

########## STEP 2: LOAD DATA ##########
# Use the user-provided Windows path (exact as requested)
file_path <- "C:\\Users\\User1\\Documents\\R Studio\\21.11\\Bank.xlsx"
cat("STEP 2: loading dataset from:", file_path, "\n\n")

# Read the first sheet (assumes header row present)
df <- readxl::read_excel(file_path, sheet = 1) %>% as_tibble()

# Quick preview
cat("----- FIRST 6 ROWS -----\n")
print(head(df, 6))

cat("\n----- COLUMN NAMES & CLASSES -----\n")
print(sapply(df, class))

cat("\nTotal rows:", nrow(df), " Total columns:", ncol(df), "\n")

# Duplicates & missingness
dup_count <- sum(duplicated(df))
cat("\nDuplicate rows found:", dup_count, "\n")

cat("\nMissing values per column:\n")
missing_summary <- df %>% summarise(across(everything(), ~ sum(is.na(.))))
print(missing_summary %>% pivot_longer(everything(), names_to = "variable", values_to = "missing_count"))

# Confirm target column exists
target_col <- "y"
if (!(target_col %in% names(df))) {
  stop(paste0("Target column '", target_col, "' not found. Edit 'target_col' variable to the correct name."))
}
cat("\nTarget distribution (", target_col, "):\n", sep = "")
print(table(df[[target_col]]))
cat("\nTarget proportions:\n")
print(prop.table(table(df[[target_col]])))

# Show which columns are character (likely categorical)
cat("\nCharacter columns detected (likely categorical):\n")
char_cols <- names(df)[sapply(df, is.character)]
print(char_cols)
cat("\nSTEP 2 complete.\n\n")

########## STEP 3: EDA & BASIC CLEANING ##########
cat("STEP 3: Starting EDA & basic cleaning...\n\n")

# Defensive: convert character columns to factors for categorical processing
if (length(char_cols) > 0) {
  df <- df %>% mutate(across(all_of(char_cols), as.factor))
  cat("Converted character columns to factors.\n")
} else {
  cat("No character columns to convert.\n")
}

# Clean and standardize target column: trim, lower-case, then factor (levels: no, yes)
df <- df %>% mutate(!!target_col := as.factor(trimws(tolower(as.character(.data[[target_col]])))))
cat("Target levels after cleaning:"); print(levels(df[[target_col]])); cat("\n")

# 3.1 Numeric variable list & summary
numeric_vars <- df %>% select(where(is.numeric)) %>% names()
cat("Numeric variables detected:", paste(numeric_vars, collapse = ", "), "\n\n")
if (length(numeric_vars) > 0) {
  numeric_summary <- df %>%
    summarise(across(all_of(numeric_vars),
                     list(min = ~min(.x, na.rm=TRUE),
                          q1  = ~quantile(.x, 0.25, na.rm=TRUE),
                          median = ~median(.x, na.rm=TRUE),
                          mean = ~mean(.x, na.rm=TRUE),
                          q3  = ~quantile(.x, 0.75, na.rm=TRUE),
                          max = ~max(.x, na.rm=TRUE)))) %>%
    pivot_longer(everything(), names_to = c("variable","stat"), names_sep = "_") %>%
    pivot_wider(names_from = stat, values_from = value)
  cat("Numeric summary table:\n")
  print(numeric_summary)
} else {
  cat("No numeric variables found.\n")
}


# 3.2 Numeric plots: COMBINED HISTOGRAMS 
if (length(numeric_vars) > 0) {
  # reshape into long format for facetting
  df_long <- df %>%
    pivot_longer(cols = all_of(numeric_vars),
                 names_to = "variable",
                 values_to = "value")
  
  p_hist_all <- ggplot(df_long, aes(x = value)) +
    geom_histogram(bins = 30, fill = "steelblue", color = "black") +
    theme_minimal() +
    facet_wrap(~ variable, scales = "free") +
    labs(title = "Histograms of Numeric Variables")
  
  print(p_hist_all)
}


# 3.3 Outlier detection via IQR for numeric vars (summary printed)
outlier_report <- tibble(variable = character(), n_outliers = integer(), pct_outliers = numeric())
for (v in numeric_vars) {
  x <- df[[v]]
  q1 <- quantile(x, 0.25, na.rm = TRUE)
  q3 <- quantile(x, 0.75, na.rm = TRUE)
  iqr <- q3 - q1
  lower <- q1 - 1.5 * iqr
  upper <- q3 + 1.5 * iqr
  n_out <- sum(x < lower | x > upper, na.rm = TRUE)
  outlier_report <- outlier_report %>% add_row(variable = v, n_outliers = n_out, pct_outliers = round(100 * n_out / nrow(df), 3))
}
cat("\nOutlier summary (IQR method):\n")
print(outlier_report)

# 3.4 Correlation heatmap (numeric)
if (length(numeric_vars) > 1) {
  corr_mat <- cor(df %>% select(all_of(numeric_vars)), use = "pairwise.complete.obs")
  corr_melt <- reshape2::melt(corr_mat)
  p_corr <- ggplot(corr_melt, aes(Var1, Var2, fill = value)) +
    geom_tile() +
    scale_fill_gradient2(low = "blue", mid = "white", high = "red", midpoint = 0) +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
    ggtitle("Correlation Heatmap (numeric variables)")
  print(p_corr)
}

# 3.5 Categorical variables: combined counts & facetted barplot (single plot)
cat_vars <- df %>% select(where(is.factor)) %>% select(-all_of(target_col)) %>% names()
cat("Categorical variables (excluding target):", paste(cat_vars, collapse = ", "), "\n\n")

if (length(cat_vars) == 0) {
  cat("No categorical variables detected (excluding target).\n")
} else {
  # Build long-format counts so we can facet
  cat_counts_long <- df %>%
    select(all_of(cat_vars)) %>%
    pivot_longer(cols = everything(), names_to = "variable", values_to = "level") %>%
    group_by(variable, level) %>%
    summarise(n = n(), .groups = "drop") %>%
    arrange(variable, desc(n)) %>%
    # keep top N levels per variable to avoid overly crowded facets (adjust N if needed)
    group_by(variable) %>%
    mutate(rank = row_number(desc(n))) %>%
    ungroup()
  
  # OPTIONAL: limit to top 12 levels per variable to keep plots readable (comment out to show all)
  TOP_N <- 12
  cat_counts_long <- cat_counts_long %>% filter(rank <= TOP_N)
  
  # For nicer ordering inside each facet: create a combined factor that preserves order per variable
  cat_counts_long <- cat_counts_long %>%
    group_by(variable) %>%
    mutate(level_ordered = factor(level, levels = rev(unique(level[order(-n)])))) %>%
    ungroup()
  
  # Facetted barplot: free y-scale (counts) and free x (level) per facet
  p_cat_all <- ggplot(cat_counts_long, aes(x = level_ordered, y = n)) +
    geom_col(fill = "steelblue") +
    facet_wrap(~ variable, scales = "free_y", ncol = 3) +
    coord_flip() +
    theme_minimal() +
    theme(
      strip.text = element_text(size = 11),
      axis.text.y = element_text(size = 9),
      axis.title.y = element_blank()
    ) +
    labs(title = "Categorical Variable Counts (top levels shown)", y = "Count")
  
  print(p_cat_all)
  
  # Print compact top-level counts for quick textual reference
  cat("\nTop levels per categorical variable (shown in plot):\n")
  cat_counts_long %>%
    group_by(variable) %>%
    slice_max(n, n = 5) %>%
    arrange(variable, desc(n)) %>%
    mutate(pct = scales::percent(n / sum(nrow(df)), accuracy = 0.1)) %>%
    select(variable, level, n) %>%
    print(n = 100)
}

cat("\nSTEP 3 complete: EDA displayed. Ready for STEP 4 (preprocessing & modelling).\n")

# NOTE: stop the parallel cluster when full script finishes (do later after modeling)
# stopCluster(cl); registerDoSEQ()


##############################################################
# STEP 4: DATA PREPROCESSING (recipes, PCA)  -- NO SMOTE in recipe
# ------------------------------------------------------------
# Purpose:
#  - Prepare data for ML
#  - Impute, dummy, center/scale (do NOT apply SMOTE here)
#  - Bake train_baked_base and test_baked
#  - We'll apply sampling inside caret::train for Over/SMOTE/Under
##############################################################

cat("\n===========================================\n")
cat("STEP 4: Starting preprocessing (recipe without SMOTE)...\n")
cat("===========================================\n\n")

# Train/test split (70/30)
set.seed(42)
train_index <- createDataPartition(df$y, p = 0.7, list = FALSE)
train_data <- df[train_index, ]
test_data  <- df[-train_index, ]

cat("Train rows:", nrow(train_data), "| Test rows:", nrow(test_data), "\n\n")

# Defensive: ensure target levels are exactly 'no','yes' (lowercase)
train_data <- train_data %>% mutate(y = factor(tolower(as.character(y)), levels = c("no","yes")))
test_data  <- test_data  %>% mutate(y = factor(tolower(as.character(y)), levels = c("no","yes")))

# Build base recipe: impute, dummy, center/scale (NO SMOTE here)
recipe_base <- recipe(y ~ ., data = train_data) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_center(all_numeric_predictors()) %>%
  step_scale(all_numeric_predictors())
# OPTIONAL: step_pca(all_numeric_predictors(), threshold = 0.95) %>%  # uncomment if desired

# Fit recipe on training data and bake both sets
prep_base <- prep(recipe_base, training = train_data)
train_baked_base <- bake(prep_base, new_data = train_data)
test_baked       <- bake(prep_base, new_data = test_data)

# Re-check target levels after bake (defensive)
train_baked_base$y <- factor(tolower(as.character(train_baked_base$y)), levels = c("no","yes"))
test_baked$y       <- factor(tolower(as.character(test_baked$y)), levels = c("no","yes"))

cat("Processed training rows:", nrow(train_baked_base), "Processed test rows:", nrow(test_baked), "\n")
cat("Class distribution (train BEFORE sampling):\n"); print(prop.table(table(train_baked_base$y)))
cat("\nSTEP 4 complete: preprocessing done (no SMOTE applied). Ready for STEP 5.\n\n")


##############################################################
# STEP 5: MODEL TRAINING (3 models × 3 sampling variants)
# - Models: glm, lda, rpart
# - Sampling: Over (up), SMOTE, Under (down) via trainControl$sampling
# - Small CV (5-fold × 2 repeats) for speed
##############################################################

cat("STEP 5: Training models with sampling variants (over / smote / under)\n\n")

# Safety checks
if (!exists("train_baked_base")) stop("train_baked_base not found. Run STEP 4 first.")
if (!exists("test_baked")) stop("test_baked not found. Run STEP 4 first.")
if (!("y" %in% names(train_baked_base))) stop("Target 'y' missing in train_baked_base.")

# sampling mapping
sampling_methods <- list(over = "up", smote = "smote", under = "down")

# base trainControl (we will set sampling per-run)
train_ctrl_base <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 2,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final",
  verboseIter = FALSE,
  sampling = NULL
)

models_to_run <- list(glm = "glm", lda = "lda", rpart = "rpart")

# storage
results_all <- list()   # results_all[[model_key]][[variant]] <- list(fit, time_s, cm, pred, prob, metrics, roc)
train_info <- tibble::tibble(Model = character(), Variant = character(), Time_secs = numeric(), BestTune = character(), CV_ROC = numeric())

# training loop
for (mkey in names(models_to_run)) {
  cat("\n--- Model:", mkey, " (method:", models_to_run[[mkey]], ") ---\n")
  results_all[[mkey]] <- list()
  
  for (vlabel in names(sampling_methods)) {
    samp <- sampling_methods[[vlabel]]
    tc <- train_ctrl_base
    tc$sampling <- samp
    
    cat(sprintf("Training %s with sampling = %s ... ", mkey, vlabel))
    set.seed(42)
    t0 <- Sys.time()
    # choose method and options (keep it simple & fast)
    if (models_to_run[[mkey]] == "rpart") {
      fit <- caret::train(y ~ ., data = train_baked_base,
                          method = "rpart",
                          metric = "ROC",
                          trControl = tc,
                          tuneLength = 5)
    } else {
      fit <- caret::train(y ~ ., data = train_baked_base,
                          method = models_to_run[[mkey]],
                          metric = "ROC",
                          trControl = tc)
    }
    t1 <- Sys.time()
    secs <- as.numeric(difftime(t1, t0, units = "secs"))
    cat("done in", round(secs,1), "s\n")
    
    # store basic info
    best_tune_str <- if (!is.null(fit$bestTune) && ncol(fit$bestTune) > 0) {
      paste(names(fit$bestTune), fit$bestTune, sep = "=", collapse = ";")
    } else "-"
    cvroc <- if (!is.null(fit$results$ROC)) max(fit$results$ROC, na.rm = TRUE) else NA_real_
    
    train_info <- train_info %>% add_row(Model = toupper(mkey), Variant = toupper(vlabel),
                                         Time_secs = round(secs,2),
                                         BestTune = best_tune_str, CV_ROC = round(as.numeric(cvroc),4))
    
    # store fit in results_all (we will evaluate on test set in STEP 6)
    results_all[[mkey]][[vlabel]] <- list(fit = fit, time_s = round(secs,2))
  }
}

cat("\nSTEP 5 complete: training finished. Models and timings stored in 'results_all' & 'train_info'.\n")
print(train_info %>% arrange(desc(CV_ROC)))
cat("\n")


##############################################################
# STEP 6: MODEL EVALUATION (REVISED VISUALS & VERTICAL TABLES)
# - Combined confusion matrices using coolwarm palette
# - Heading for each model; placeholder if a variant missing (no "n/a" stamp)
# - Vertical summary tables per variant (Metrics down the rows)
##############################################################

cat("STEP 6 (REVISED): MODEL EVALUATION - started\n\n")

# Safety checks (same as before)
if (!exists("results_all")) stop("results_all not found. Run STEP 5 first.")
if (!exists("test_baked")) stop("test_baked not found. Run STEP 4 first.")
if (!("y" %in% names(test_baked))) stop("Target 'y' missing in test_baked.")

library(cowplot)
library(pROC)
library(ggplot2)
library(dplyr)
library(tibble)
library(grid)    # for placeholder grobs
if (!requireNamespace("RColorBrewer", quietly = TRUE)) install.packages("RColorBrewer")
cols_coolwarm <- RColorBrewer::brewer.pal(11, "RdBu") %>% rev()  # coolwarm-like (blue->white->red)

# Helper functions (safe, similar to your prior ones)
mcc_calc <- function(pred, obs) {
  tab <- table(Pred = as.character(pred), Obs = as.character(obs))
  get <- function(r,c) if (r %in% rownames(tab) && c %in% colnames(tab)) as.numeric(tab[r,c]) else 0
  tp <- get("yes","yes"); tn <- get("no","no"); fp <- get("yes","no"); fn <- get("no","yes")
  num <- (tp*tn) - (fp*fn)
  den <- sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
  if (is.na(den) || den == 0) return(0) else return(num/den)
}
metrics_from_cm <- function(cm) {
  byClass <- cm$byClass; overall <- cm$overall
  safe <- function(x,name) if (!is.null(x) && name %in% names(x)) as.numeric(x[name]) else NA_real_
  recall <- safe(byClass,"Recall"); if (is.na(recall)) recall <- safe(byClass,"Sensitivity")
  precision <- safe(byClass,"Precision"); specificity <- safe(byClass,"Specificity"); f1 <- safe(byClass,"F1")
  acc <- safe(overall,"Accuracy")
  gmean <- if (!is.na(recall) && !is.na(specificity)) sqrt(recall * specificity) else NA_real_
  list(Accuracy = acc, Precision = precision, Recall = recall, Specificity = specificity, F1 = f1, GMean = gmean)
}

# clean helper to create a coolwarm confusion matrix plot
make_cm_plot_cool <- function(cm_obj = NULL, title_text = "Missing", subtitle = "") {
  if (is.null(cm_obj) || is.null(cm_obj$table) || length(cm_obj$table) == 0) {
    # placeholder: neat empty plot with message (no crude 'n/a')
    gp <- ggplot() + theme_void() +
      annotate("text", x = 0.5, y = 0.6, label = "Variant missing", size = 5, colour = "grey40") +
      ggtitle(title_text) + labs(subtitle = subtitle) +
      theme(plot.title = element_text(hjust = 0.5, face = "bold"),
            plot.subtitle = element_text(hjust = 0.5))
    return(gp)
  }
  dfcm <- as.data.frame(as.table(cm_obj$table))
  colnames(dfcm) <- c("Prediction","Reference","Freq")
  # ensure factor order is no, yes
  dfcm$Prediction <- factor(as.character(dfcm$Prediction), levels = c("no","yes"))
  dfcm$Reference  <- factor(as.character(dfcm$Reference),  levels = c("no","yes"))
  p <- ggplot(dfcm, aes(x = Prediction, y = Reference, fill = Freq)) +
    geom_tile(color = "white") +
    geom_text(aes(label = Freq), size = 6, color = "white") +
    scale_fill_gradientn(colors = cols_coolwarm, limits = c(min(dfcm$Freq, na.rm = TRUE), max(dfcm$Freq, na.rm = TRUE))) +
    ggtitle(title_text) + labs(subtitle = subtitle) +
    theme_minimal() +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"),
          plot.subtitle = element_text(hjust = 0.5),
          axis.title = element_text(size = 10))
  return(p)
}

# small helper to pivot a single-row metrics tibble to vertical (metric | value)
print_vertical_metrics <- function(df_row, heading = "") {
  if (is.null(df_row) || nrow(df_row) == 0) {
    cat("No metrics to display for", heading, "\n\n")
    return(invisible(NULL))
  }
  # select the main metric columns and melt
  to_show <- df_row %>%
    select(-Model) %>%
    pivot_longer(everything(), names_to = "Metric", values_to = "Value")
  cat("\n--- ", heading, " ---\n", sep = "")
  print(to_show, n = nrow(to_show))
  cat("\n")
}

# MAIN loop: for each model in results_all produce combined plots & vertical tables
for (mkey in names(results_all)) {
  cat("\n######## Evaluating model:", toupper(mkey), "########\n")
  variants <- results_all[[mkey]]   # expects $over, $smote, $under OR some subset
  variant_rows <- list()
  roc_dfs <- list()
  cm_plots <- list()
  
  for (vlabel in c("over","smote","under")) {
    vexists <- vlabel %in% names(variants)
    if (!vexists) {
      # store NULL to generate placeholder later
      cm_plots[[vlabel]] <- NULL
      variant_rows[[vlabel]] <- NULL
      next
    }
    
    fitinfo <- variants[[vlabel]]
    fit <- fitinfo$fit
    
    # Predictions on test set (safe)
    pred_class <- tryCatch(predict(fit, newdata = test_baked), error = function(e) rep(NA, nrow(test_baked)))
    pred_prob  <- tryCatch(predict(fit, newdata = test_baked, type = "prob")[, "yes"], error = function(e) rep(NA_real_, nrow(test_baked)))
    
    # Confusion matrix - robust
    cm_obj <- tryCatch(caret::confusionMatrix(pred_class, test_baked$y, positive = "yes"), 
                       error = function(e) {
                         tab <- table(Pred = as.character(pred_class), Obs = as.character(test_baked$y))
                         cm_fake <- list(table = tab, overall = c(Accuracy = NA), byClass = c(Precision = NA, Recall = NA, Specificity = NA, F1 = NA))
                         class(cm_fake) <- "confusionMatrix"
                         cm_fake
                       })
    
    # metrics & mcc & roc
    mets <- metrics_from_cm(cm_obj)
    mcc_val <- tryCatch(mcc_calc(pred_class, test_baked$y), error = function(e) NA_real_)
    roc_obj <- NULL; auc_val <- NA_real_
    if (!all(is.na(pred_prob))) {
      roc_obj <- tryCatch(pROC::roc(response = test_baked$y, predictor = pred_prob, levels = c("no","yes"), quiet = TRUE), error = function(e) NULL)
      if (!is.null(roc_obj)) auc_val <- as.numeric(pROC::auc(roc_obj))
    }
    
    # safe confusion counts
    cm_tab <- cm_obj$table
    get_safe <- function(r,c) if (r %in% rownames(cm_tab) && c %in% colnames(cm_tab)) as.integer(cm_tab[r,c]) else 0L
    TP <- get_safe("yes","yes"); TN <- get_safe("no","no"); FP <- get_safe("yes","no"); FN <- get_safe("no","yes")
    
    # attempt to locate training info if available else use fitinfo$time_s
    tr_row <- train_info %>% filter(toupper(Model) == toupper(mkey) & toupper(Variant) == toupper(vlabel))
    time_taken <- if (nrow(tr_row)==0) (fitinfo$time_s %||% NA_real_) else tr_row$Time_secs
    cvroc <- if (nrow(tr_row)==0) NA_real_ else tr_row$CV_ROC
    
    # assemble one-row tibble with metrics (keeps same columns as before)
    variant_rows[[vlabel]] <- tibble::tibble(
      Model = toupper(mkey),
      Variant = toupper(vlabel),
      Test_Examples = TP + TN + FP + FN,
      TP = TP, TN = TN, FP = FP, FN = FN,
      Correctly_Classified = TP + TN,
      Miss_Classified = FP + FN,
      AUC = ifelse(is.na(auc_val), NA_real_, round(auc_val,4)),
      CV_ROC = ifelse(is.na(cvroc), NA_real_, round(cvroc,4)),
      Accuracy = round(mets$Accuracy,4),
      Precision = round(mets$Precision,4),
      Specificity = round(mets$Specificity,4),
      Recall = round(mets$Recall,4),
      F1 = round(mets$F1,4),
      GMean = round(mets$GMean,4),
      MCC = round(mcc_val,4),
      Time_secs = round(as.numeric(time_taken),2)
    )
    
    # store roc df if available
    if (!is.null(roc_obj) && length(roc_obj$sensitivities) > 0) {
      roc_dfs[[vlabel]] <- data.frame(fpr = 1 - roc_obj$specificities, tpr = roc_obj$sensitivities, Variant = toupper(vlabel))
    }
    
    # create coolwarm cm plot
    cm_plots[[vlabel]] <- make_cm_plot_cool(cm_obj, title_text = paste(toupper(mkey), "-", toupper(vlabel)), subtitle = "")
  } # end variant loop
  
  # -------------------------
  # 1) Combined confusion matrices: top: Over | SMOTE, bottom centered Under
  # -------------------------
  # ensure placeholders if a variant missing
  p_over  <- cm_plots[["over"]]  %||% make_cm_plot_cool(NULL, title_text = paste(toupper(mkey), "- OVER"))
  p_smote <- cm_plots[["smote"]] %||% make_cm_plot_cool(NULL, title_text = paste(toupper(mkey), "- SMOTE"))
  p_under <- cm_plots[["under"]] %||% make_cm_plot_cool(NULL, title_text = paste(toupper(mkey), "- UNDER"))
  
  top_row <- plot_grid(p_over + theme(plot.title = element_text(size=12)),
                       p_smote + theme(plot.title = element_text(size=12)), ncol = 2, labels = NULL)
  # center the bottom (Under) using empty grobs either side
  bottom_row <- plot_grid(NULL, p_under + theme(plot.title = element_text(size=12)), NULL, ncol = 3, rel_widths = c(0.18, 0.64, 0.18))
  combined_cm <- plot_grid(
    ggdraw() + draw_label(paste("Combined Confusion Matrices —", toupper(mkey)), fontface='bold', x=0.5, hjust=0.5, size=14),
    top_row, bottom_row, ncol = 1, rel_heights = c(0.08, 1, 0.9)
  )
  
  print(combined_cm)
  
  # -------------------------
  # 2) ROC overlay (3 lines) with AUC labels in subtitle
  # -------------------------
  if (length(roc_dfs) > 0) {
    roc_all <- bind_rows(roc_dfs)
    p_roc <- ggplot(roc_all, aes(x = fpr, y = tpr, color = Variant)) +
      geom_line(size = 1) +
      geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
      theme_minimal() +
      labs(x = "False Positive Rate", y = "True Positive Rate",
           title = paste("ROC Curves —", toupper(mkey))) +
      theme(plot.title = element_text(hjust = 0.5))
    
    # build AUC subtitle from available variant_rows
    auc_labels <- c()
    for (v in c("over","smote","under")) {
      vr <- variant_rows[[v]]
      if (!is.null(vr)) {
        a <- vr$AUC
        auc_labels <- c(auc_labels, paste0(toupper(v), " AUC=", ifelse(is.na(a), "NA", format(a, nsmall=4))))
      }
    }
    if (length(auc_labels) > 0) p_roc <- p_roc + labs(subtitle = paste(auc_labels, collapse = "  |  "))
    print(p_roc)
  } else {
    message("No ROC curves available for model: ", mkey)
  }
  
  # -------------------------
  # 3) Vertical summary tables per variant (clear heading)
  # -------------------------
  cat("\n====== Vertical Summary Tables for model:", toupper(mkey), "======\n")
  for (v in c("over","smote","under")) {
    vr <- variant_rows[[v]]
    heading <- paste(toupper(mkey), "-", toupper(v))
    if (is.null(vr)) {
      cat("\n", heading, ": Variant missing or not available. Skipping table.\n\n", sep = "")
      next
    }
    # pivot to vertical and print nicely
    vert <- vr %>%
      select(-Model, -Variant) %>%
      pivot_longer(everything(), names_to = "Metric", values_to = "Value")
    cat("\n---", heading, "---\n")
    print(vert, n = nrow(vert))
    # optional pretty kable if available
    if (requireNamespace("knitr", quietly = TRUE) && requireNamespace("kableExtra", quietly = TRUE)) {
      print(knitr::kable(vert, col.names = c("Metric","Value")) %>% kableExtra::kable_styling(position = "left", full_width = FALSE))
    }
    cat("\n")
  }
  
} # end model loop

cat("\nSTEP 6 (REVISED) complete: evaluation finished. 'results_all' visualised & tables printed.\n")

# STOP parallel cluster (optional)
if (exists("cl")) {
  tryCatch({ stopCluster(cl); registerDoSEQ(); cat("Parallel cluster stopped.\n") }, error = function(e) { message("Cluster stop message: ", e$message) })
}

