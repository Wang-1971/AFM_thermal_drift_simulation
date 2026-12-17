/* Generated from the recorded predictive-drift and SimuScan result CSVs. */
window.RESEARCH_DATA = {
  "sources": {
    "benchmark": "predictive_drift_bench/outputs/trajectory_results.csv",
    "simuscan": "simuscan_drift/docs/results/simuscan_geometric_metrics.csv"
  },
  "benchmark": {
    "A|rigid|0.0": [
      {
        "frame": 30.0,
        "adjacent": 0.052400517606173654,
        "global": 0.02247398008022717
      },
      {
        "frame": 60.0,
        "adjacent": 0.05334880877954501,
        "global": 0.014398892247929191
      },
      {
        "frame": 120.0,
        "adjacent": 0.01838578582459285,
        "global": 0.018566095691681134
      }
    ],
    "A|rigid|0.5": [
      {
        "frame": 30.0,
        "adjacent": 0.18214696564243826,
        "global": 0.06370334394293307
      },
      {
        "frame": 60.0,
        "adjacent": 0.19196285367939864,
        "global": 0.10684609190059996
      },
      {
        "frame": 120.0,
        "adjacent": 0.12670510587922915,
        "global": 0.10295685242263748
      }
    ],
    "A|raster|0.0": [
      {
        "frame": 30.0,
        "adjacent": 1.926714875402177,
        "global": 1.734189730814054
      },
      {
        "frame": 60.0,
        "adjacent": 4.189458457131182,
        "global": 3.756647255181021
      },
      {
        "frame": 120.0,
        "adjacent": 7.678390813970856,
        "global": 7.026402397205023
      }
    ],
    "A|raster|0.5": [
      {
        "frame": 30.0,
        "adjacent": 1.9765673242216144,
        "global": 1.8388373753032923
      },
      {
        "frame": 60.0,
        "adjacent": 4.1545047386727845,
        "global": 3.688126040854172
      },
      {
        "frame": 120.0,
        "adjacent": 7.559382607117892,
        "global": 6.959380526675265
      }
    ],
    "B|rigid|0.0": [
      {
        "frame": 30.0,
        "adjacent": 0.06794343685038856,
        "global": 0.0196760935630299
      },
      {
        "frame": 60.0,
        "adjacent": 0.03718336872082858,
        "global": 0.018949141749020414
      },
      {
        "frame": 120.0,
        "adjacent": 0.021625111226479265,
        "global": 0.021065144199944746
      }
    ],
    "B|rigid|0.5": [
      {
        "frame": 30.0,
        "adjacent": 0.12330948376915637,
        "global": 0.10967132287683275
      },
      {
        "frame": 60.0,
        "adjacent": 0.13660334035337995,
        "global": 0.15444638564540814
      },
      {
        "frame": 120.0,
        "adjacent": 0.1285174972288071,
        "global": 0.11127506514973456
      }
    ],
    "B|raster|0.0": [
      {
        "frame": 30.0,
        "adjacent": 1.492342439864275,
        "global": 1.3145319334714378
      },
      {
        "frame": 60.0,
        "adjacent": 3.225306673603261,
        "global": 2.8999010027328604
      },
      {
        "frame": 120.0,
        "adjacent": 5.634869527257046,
        "global": 5.416099701611386
      }
    ],
    "B|raster|0.5": [
      {
        "frame": 30.0,
        "adjacent": 1.4782270645023663,
        "global": 1.2747192579578013
      },
      {
        "frame": 60.0,
        "adjacent": 3.3546343392048894,
        "global": 3.018658558105394
      },
      {
        "frame": 120.0,
        "adjacent": 5.505905898275832,
        "global": 5.309919234596087
      }
    ]
  },
  "simuscan": {
    "mAP50-95": {
      "test_clean": {
        "label": "Clean",
        "base": 0.750770918820965,
        "tuned": 0.8582271701088718
      },
      "test_drift_mild": {
        "label": "Mild",
        "base": 0.7681339010682995,
        "tuned": 0.8656634274261371
      },
      "test_drift_medium": {
        "label": "Medium",
        "base": 0.7432599041164425,
        "tuned": 0.8193652437916528
      },
      "test_drift_severe": {
        "label": "Severe",
        "base": 0.7467652845290027,
        "tuned": 0.8285317890102946
      }
    },
    "mAP50": {
      "test_clean": {
        "label": "Clean",
        "base": 1.0,
        "tuned": 1.0
      },
      "test_drift_mild": {
        "label": "Mild",
        "base": 1.0,
        "tuned": 1.0
      },
      "test_drift_medium": {
        "label": "Medium",
        "base": 1.0,
        "tuned": 1.0
      },
      "test_drift_severe": {
        "label": "Severe",
        "base": 0.9632258592238534,
        "tuned": 0.9900990099009901
      }
    }
  }
};
