"""Robotarium data collection with three figure eights and staggered speed changes."""

import os

from rmpc.tracking_profiles import run_speed_tracking

LOCAL_SIM = True

if __name__ == "__main__":
    run_speed_tracking("figure8", LOCAL_SIM, out_dir=os.environ.get("RMPC_OUT", "."))
