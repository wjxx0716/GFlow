from pathlib import Path
import torch
import utils
def calculate_velocity(flow, fps1=30, pixel_to_physical_factor=0.1):
    """
    计算光流数据中每个像素的速度

    参数:
    flow (torch.Tensor): 光流数据，形状为 (H, W, 2)
    fps (float): 帧率
    pixel_to_physical_factor (float): 像素到实际物理距离的转换因子

    返回:
    torch.Tensor: 每个像素的速度，形状为 (H, W)
    """
    # 计算帧间隔时间
    frame_interval = 1 / fps1

    # 提取光流数据的 x 和 y 分量
    flow_x = flow[..., 0]
    flow_y = flow[..., 1]

    # 计算每个像素的位移大小
    displacement = torch.sqrt(flow_x**2 + flow_y**2)

    # 计算每个像素的速度
    velocity = displacement * pixel_to_physical_factor / frame_interval
    # print(velocity)
    # print(velocity.shape)
    average_velocity = torch.mean(velocity).item()
    max_value = torch.max(velocity).item()


    return average_velocity,max_value

#运行示例
# sequence_path='../data/car-turn/car-turn/car-turn'
# sequence_path='../data/blackswan/blackswan/blackswan'
sequence_path='../data/davis/dance-jump/dance-jump'
flow_paths = sorted(Path(str(sequence_path)+'_flow_unimatch').glob("*pred.flo"))
# torch.set_printoptions(threshold=torch.inf)


def auto_densify(flow,speed_threshold,densify_times,densify_interval,iterations_after):
    img_spd,max_speed = calculate_velocity(flow)
    # print(img_spd)
    if max_speed >= speed_threshold:
        densify_times = ((max_speed-20)//30)+1
        densify_interval = int(iterations_after/(densify_times+1))
    elif max_speed < speed_threshold:
        densify_times = max(2, (max_speed-20)//30)
        densify_interval = int(iterations_after / (densify_times+1))
    return densify_times,densify_interval

interations_after = 300
densify_interval = 150
densify_times = 2
for i, img_path in enumerate(flow_paths[:]):
    gt_flow = utils.read_flow(flow_paths[i], resize=480, blur=False)
    ims, max1 = calculate_velocity(gt_flow)
    densify_times, densify_interval=auto_densify(flow=gt_flow,speed_threshold=50,densify_times=densify_times,densify_interval=densify_interval,iterations_after=interations_after)
    print(ims)
    print((max1))
    print(densify_times)
    print(densify_interval)

