# Detected DICT_4X4_50 ArUco marker pose in camera frame
int32 id
string source_camera        # "phone_front" | "esp32_cam"
float64 x                   # meters in camera frame (+right or +forward after optical->base transform)
float64 y
float64 z
float64 yaw_rad             # relative marker yaw in base frame
float64 bearing_rad         # horizontal bearing from optical axis
float64 reproj_error_px     # solvePnP reprojection RMSE (px)
float64 confidence          # [0.0, 1.0]
