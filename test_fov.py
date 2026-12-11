from segdepth.nusc.sensors import CameraModel
from nuscenes.nuscenes import NuScenes

nusc = NuScenes(version='v1.0-mini', dataroot='nscenes', verbose=False)
cam_token = nusc.get('sample_data', 'your_sample_token')['data']['CAM_FRONT']
cam = CameraModel.from_nusc(nusc, cam_token)

fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
h_fov = 2 * np.arctan2(cam.width / 2, fx) * 180 / np.pi
v_fov = 2 * np.arctan2(cam.height / 2, fy) * 180 / np.pi
print(f"Horizontal FOV: {h_fov:.1f}°, Vertical FOV: {v_fov:.1f}°")
