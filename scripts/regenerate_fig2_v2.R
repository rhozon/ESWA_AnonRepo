########################################################################
# regenerate_fig2_v2.R — Improved Figure 2 for COMPAG
# Professional style matching Elsevier agricultural journals
########################################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(scales)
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

# Muted colorblind-safe palette (Okabe-Ito inspired, 8 distinct colors)
COMM_COLORS <- c(
  "Corn"           = "#D4A017",  # golden/amber
  "Oats"           = "#7B8D42",  # olive green
  "KC HRW Wheat"   = "#C05746",  # terracotta red
  "Rough Rice"     = "#2E86AB",  # steel blue
  "Feeder Cattle"  = "#8B4F6F",  # mauve
  "Soybeans"       = "#3D7A3D",  # forest green
  "Soybean Meal"   = "#E8853B",  # burnt orange
  "Soybean Oil"    = "#5C6BC0"   # indigo
)

cat("Generating improved Figure 2...\n")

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
  xmin  = as.Date(c("2012-06-01", "2020-03-01", "2022-02-24")),
  xmax  = as.Date(c("2012-09-30", "2020-07-31", "2022-06-30")),
  label = c("2012\nDrought", "COVID-19", "Russia-\nUkraine")
)

# Mid-date for annotation placement
crises <- crises %>%
  mutate(xmid = xmin + (xmax - xmin) / 2)

p2 <- ggplot(prices, aes(x = Date, y = Price)) +
  # Crisis shading — soft blue-gray
  geom_rect(data = crises, inherit.aes = FALSE,
            aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf),
            fill = "#E8EDF2", alpha = 0.8) +
  # Price line — colored per commodity
  geom_line(aes(color = CommodityLabel), linewidth = 0.35, show.legend = FALSE) +
  scale_color_manual(values = COMM_COLORS) +
  # Facet layout: 2 rows x 4 cols (wider, better for time series)
  facet_wrap(~CommodityLabel, ncol = 4, scales = "free_y") +
  # X axis
  scale_x_date(
    date_breaks = "4 years", date_labels = "%Y",
    expand = expansion(mult = c(0.02, 0.02))
  ) +
  # Y axis
  scale_y_continuous(labels = comma_format()) +
  labs(x = NULL, y = "Price (USD)") +
  # Professional theme
  theme_bw(base_size = 10, base_family = "") +
  theme(
    # Strip (facet label) styling — clean, bold, left-aligned
    strip.background = element_rect(fill = "#F5F5F5", color = "gray70", linewidth = 0.3),
    strip.text = element_text(face = "bold", size = 9, hjust = 0.05,
                              margin = margin(t = 3, b = 3, l = 4, r = 4)),
    # Panel
    panel.border = element_rect(color = "gray60", linewidth = 0.4),
    panel.grid.major.y = element_line(color = "gray92", linewidth = 0.3),
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank(),
    panel.spacing.x = unit(0.8, "lines"),
    panel.spacing.y = unit(0.6, "lines"),
    # Axes
    axis.text.x = element_text(size = 7.5, color = "gray30"),
    axis.text.y = element_text(size = 7.5, color = "gray30"),
    axis.title.y = element_text(size = 9, color = "gray20", margin = margin(r = 8)),
    axis.ticks = element_line(color = "gray60", linewidth = 0.3),
    axis.ticks.length = unit(1.5, "pt"),
    # Margins
    plot.margin = margin(t = 5, r = 10, b = 5, l = 5)
  )

ggsave("output/rnw_prices-1.pdf", p2,
       width = 10, height = 5.5, device = cairo_pdf)
cat("  -> output/rnw_prices-1.pdf\n")

# Also save PNG for quick preview
ggsave("output/rnw_prices-1.png", p2,
       width = 10, height = 5.5, dpi = 300)
cat("  -> output/rnw_prices-1.png (preview)\n")

cat("\nDone!\n")
