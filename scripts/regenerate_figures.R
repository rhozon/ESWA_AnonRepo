########################################################################
# regenerate_figures.R — Regenerate all 4 knitr figures for 8 commodities
# Produces: rnw_prices-1.pdf, rnw_conformal-1.pdf,
#           rnw_ecm_params-1.pdf, rnw_case_study-1.pdf
########################################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(scales)
  library(patchwork)
})

BASE_DIR <- file.path(Sys.getenv("USERPROFILE"),
                      "OneDrive - Grupo Marista", "Doutorado",
                      "Artigo - Early Warnings for food security",
                      "commodity_regime_project")
setwd(BASE_DIR)

COMMS <- c("Corn", "Oats", "KC_HRW_Wheat", "Rough_Rice",
           "Feeder_Cattle", "Soybeans", "Soybean_Meal", "Soybean_Oil")

COMM_LABELS <- c(
  "Corn" = "Corn", "Oats" = "Oats",
  "KC_HRW_Wheat" = "KC HRW Wheat", "Rough_Rice" = "Rough Rice",
  "Feeder_Cattle" = "Feeder Cattle", "Soybeans" = "Soybeans",
  "Soybean_Meal" = "Soybean Meal", "Soybean_Oil" = "Soybean Oil"
)

cat("================================================================\n")
cat("REGENERATING FIGURES FOR 8 COMMODITIES\n")
cat("================================================================\n\n")

# =====================================================================
# FIGURE 2: Prices (8 commodities, 2x4 facets)
# =====================================================================
cat("Figure 2: Daily prices...\n")

prices <- read_csv("data/commodity_prices.csv", show_col_types = FALSE) %>%
  select(Date, all_of(COMMS)) %>%
  mutate(Date = as.Date(Date)) %>%
  pivot_longer(-Date, names_to = "Commodity", values_to = "Price") %>%
  mutate(
    CommodityLabel = COMM_LABELS[Commodity],
    CommodityLabel = factor(CommodityLabel,
      levels = c("Corn", "Oats", "KC HRW Wheat", "Rough Rice",
                 "Feeder Cattle", "Soybeans", "Soybean Meal", "Soybean Oil"))
  )

crises <- tibble(
  xmin = as.Date(c("2012-06-01", "2020-03-01", "2022-02-24")),
  xmax = as.Date(c("2012-09-30", "2020-07-31", "2022-06-30")),
  label = c("US Drought", "COVID-19", "Russia-Ukraine")
)

p2 <- ggplot(prices, aes(x = Date, y = Price)) +
  geom_rect(data = crises, inherit.aes = FALSE,
            aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf),
            fill = "gray85", alpha = 0.5) +
  geom_line(linewidth = 0.3, color = "gray25") +
  facet_wrap(~CommodityLabel, ncol = 2, scales = "free_y") +
  scale_x_date(date_breaks = "4 years", date_labels = "%Y",
               expand = expansion(mult = c(0.01, 0.01))) +
  scale_y_continuous(labels = comma_format()) +
  labs(x = NULL, y = "Price (USD)") +
  theme_minimal(base_size = 10) +
  theme(
    strip.text = element_text(face = "bold", size = 9, hjust = 0),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.spacing = unit(0.6, "lines"),
    axis.text.x = element_text(size = 7),
    axis.text.y = element_text(size = 7),
    plot.margin = margin(5, 10, 5, 5)
  )

ggsave("output/rnw_prices-1.pdf", p2, width = 10, height = 9, device = cairo_pdf)
cat("  -> output/rnw_prices-1.pdf\n")

# =====================================================================
# FIGURE 3: Conformal ACI
# =====================================================================
cat("Figure 3: Conformal ACI coverage...\n")

aci <- read_csv("output/table_conformal_aci_comparison.csv", show_col_types = FALSE) %>%
  mutate(
    Nominal_Coverage = 1 - Alpha,
    Method_Type = ifelse(grepl("ACI", Method), "ACI (best gamma)", "Static conformal"),
    Variant = factor(Variant, levels = c("RA-XGB-Full", "XGB-Base"))
  )

aci_best <- aci %>%
  group_by(Variant, Alpha, Method_Type) %>%
  slice_max(Avg_F1, n = 1, with_ties = FALSE) %>%
  ungroup()

p3 <- ggplot(aci_best, aes(x = Nominal_Coverage, y = Avg_Coverage,
                            linetype = Method_Type, shape = Method_Type)) +
  geom_abline(slope = 1, intercept = 0, color = "gray80", linewidth = 0.5) +
  geom_line(color = "gray30", linewidth = 0.6) +
  geom_point(color = "gray20", size = 2.5, fill = "gray40", stroke = 0.6) +
  scale_shape_manual(values = c("ACI (best gamma)" = 21, "Static conformal" = 24)) +
  scale_linetype_manual(values = c("ACI (best gamma)" = "solid", "Static conformal" = "dashed")) +
  scale_x_continuous(breaks = c(0.80, 0.85, 0.90, 0.95),
                     labels = percent_format(accuracy = 1),
                     limits = c(0.78, 0.97)) +
  scale_y_continuous(labels = percent_format(accuracy = 1),
                     limits = c(0.78, 0.97)) +
  facet_wrap(~Variant) +
  labs(x = "Nominal coverage (1 - alpha)", y = "Empirical coverage") +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(size = 9),
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.margin = margin(5, 10, 5, 5)
  )

ggsave("output/rnw_conformal-1.pdf", p3, width = 8, height = 4, device = cairo_pdf)
cat("  -> output/rnw_conformal-1.pdf\n")

# =====================================================================
# FIGURE 4: ECM parameters
# =====================================================================
cat("Figure 4: ECM parameters...\n")

ecm_all <- read_csv("output/table_ecm_monthly_parameters.csv", show_col_types = FALSE)

ecm <- ecm_all %>%
  filter(Alpha_Speed < 0, Beta_LongRun > 0, HalfLife_Months < 100) %>%
  mutate(
    CommodityLabel = COMM_LABELS[Commodity],
    CommodityLabel = ifelse(is.na(CommodityLabel), Commodity, CommodityLabel),
    Label = paste0(Country, " \u2013 ", CommodityLabel),
    Label = fct_reorder(Label, HalfLife_Months)
  )

p_beta <- ggplot(ecm, aes(x = Beta_LongRun, y = Label)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "gray75", linewidth = 0.4) +
  geom_segment(aes(x = Beta_CI_Lo, xend = Beta_CI_Hi, yend = Label),
               color = "gray50", linewidth = 0.6) +
  geom_point(size = 2.5, shape = 21, fill = "gray30", color = "black", stroke = 0.5) +
  labs(x = expression("Long-run elasticity (" * beta * ")"), y = NULL,
       subtitle = expression(bold("A)") ~ "Long-run elasticity" ~ beta)) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    plot.subtitle = element_text(size = 10, face = "plain"),
    axis.text.y = element_text(size = 8)
  )

p_alpha <- ggplot(ecm, aes(x = Alpha_Speed, y = Label)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray75", linewidth = 0.4) +
  geom_segment(aes(x = Alpha_CI_Lo, xend = Alpha_CI_Hi, yend = Label),
               color = "gray50", linewidth = 0.6) +
  geom_point(size = 2.5, shape = 21, fill = "gray30", color = "black", stroke = 0.5) +
  annotate("text", x = min(ecm$Alpha_CI_Lo, na.rm = TRUE) * 0.9,
           y = nrow(ecm) + 0.3, label = "Faster adjustment -->",
           hjust = 0, size = 3, color = "gray50", fontface = "italic") +
  labs(x = expression("Adjustment speed (" * alpha * ")"), y = NULL,
       subtitle = expression(bold("B)") ~ "Error-correction speed" ~ alpha)) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    plot.subtitle = element_text(size = 10, face = "plain"),
    axis.text.y = element_text(size = 8)
  )

p4 <- p_beta / p_alpha + plot_layout(heights = c(1, 1))

ggsave("output/rnw_ecm_params-1.pdf", p4, width = 9, height = 8, device = cairo_pdf)
cat("  -> output/rnw_ecm_params-1.pdf\n")

# =====================================================================
# FIGURE 5: Case study — KC HRW Wheat
# =====================================================================
cat("Figure 5: Case study 2022...\n")

wheat <- read_csv("data/commodity_prices.csv", show_col_types = FALSE) %>%
  mutate(Date = as.Date(Date)) %>%
  filter(Date >= as.Date("2021-10-01"), Date <= as.Date("2022-07-31")) %>%
  select(Date, Price = KC_HRW_Wheat)

peak_row <- wheat %>% filter(Price == max(Price, na.rm = TRUE)) %>% slice(1)
pre_inv <- wheat %>% filter(Date <= as.Date("2022-02-23")) %>%
  filter(Date == max(Date)) %>% slice(1)
pct_change <- round(100 * (peak_row$Price / pre_inv$Price - 1))

p_top <- ggplot(wheat, aes(x = Date, y = Price)) +
  geom_line(linewidth = 0.5, color = "gray25") +
  geom_vline(xintercept = as.Date("2022-02-24"), linetype = "dashed",
             color = "gray40", linewidth = 0.6) +
  geom_vline(xintercept = as.Date("2022-02-22"), linetype = "dotted",
             color = "gray40", linewidth = 0.6) +
  annotate("text", x = as.Date("2022-02-26"), y = max(wheat$Price) * 0.97,
           label = "Russia invades\nUkraine (Feb 24)", hjust = 0,
           size = 2.8, color = "gray30", fontface = "italic") +
  annotate("text", x = as.Date("2022-02-20"), y = max(wheat$Price) * 0.82,
           label = "Tier 2 alert\n(Feb 22)", hjust = 1,
           size = 2.8, color = "gray30", fontface = "italic") +
  annotate("point", x = peak_row$Date, y = peak_row$Price,
           shape = 24, size = 2.5, fill = "gray40", color = "black") +
  annotate("text", x = peak_row$Date + 5, y = peak_row$Price,
           label = sprintf("Peak: $%.0f\n(+%d%%)", peak_row$Price, pct_change),
           hjust = 0, size = 2.8, color = "gray30") +
  labs(subtitle = expression(bold("A)") ~ "CBOT KC HRW Wheat (Oct 2021 \u2013 Jul 2022)"),
       y = "Price (USD/bushel)", x = NULL) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.minor = element_blank(),
    plot.subtitle = element_text(size = 10)
  )

# Panel B: ECM transmission curves for KC_HRW_Wheat
ecm_wheat <- read_csv("output/table_ecm_monthly_parameters.csv",
                       show_col_types = FALSE) %>%
  filter(Commodity == "KC_HRW_Wheat", Alpha_Speed < 0, Beta_LongRun > 0,
         HalfLife_Months < 100)

if (nrow(ecm_wheat) == 0) {
  cat("  WARNING: No KC_HRW_Wheat ECM pairs with HL<100. Using all wheat-like pairs.\n")
  ecm_wheat <- read_csv("output/table_ecm_monthly_parameters.csv",
                         show_col_types = FALSE) %>%
    filter(Commodity == "KC_HRW_Wheat", Alpha_Speed < 0, Beta_LongRun > 0) %>%
    slice_min(HalfLife_Months, n = 4)
}

curves <- ecm_wheat %>%
  rowwise() %>%
  do({
    row <- .
    months <- 0:100
    pct <- pmax(0, pmin(1, 1 - (1 + row$Alpha_Speed)^months)) * 100
    tibble(Country = row$Country, Month = months, Pct = pct,
           HL = round(row$HalfLife_Months),
           Beta = row$Beta_LongRun)
  }) %>%
  ungroup() %>%
  mutate(Label = paste0(Country, " (HL=", HL, " mo, \u03b2=", sprintf("%.2f", Beta), ")"))

n_lines <- length(unique(curves$Label))
line_types <- c("solid", "longdash", "dotdash", "dotted", "twodash")[1:n_lines]

p_bot <- ggplot(curves, aes(x = Month, y = Pct, group = Label)) +
  geom_hline(yintercept = 50, linetype = "dashed", color = "gray80", linewidth = 0.4) +
  geom_line(aes(linetype = Label), color = "gray30", linewidth = 0.5) +
  scale_linetype_manual(values = line_types) +
  annotate("text", x = max(curves$Month) - 2, y = 53, label = "50% transmitted",
           size = 2.8, color = "gray50", fontface = "italic", hjust = 1) +
  labs(subtitle = expression(bold("B)") ~ "ECM: KC HRW wheat shock transmission to local markets"),
       y = "% of CBOT shock transmitted", x = "Months after CBOT shock") +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.minor = element_blank(),
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(size = 7.5),
    plot.subtitle = element_text(size = 10)
  )

p5 <- p_top / p_bot + plot_layout(heights = c(1, 1))

ggsave("output/rnw_case_study-1.pdf", p5, width = 10, height = 8, device = cairo_pdf)
cat("  -> output/rnw_case_study-1.pdf\n")

cat("\n================================================================\n")
cat("ALL FIGURES REGENERATED SUCCESSFULLY\n")
cat("================================================================\n")
