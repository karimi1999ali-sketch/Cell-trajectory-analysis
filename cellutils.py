from io import StringIO
import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured
from scipy.signal import savgol_filter



def parse_tracking(paths, names):
    def __check_for_discontinuities(array):
        loc = np.argwhere(np.diff(array[:,0].T) != 1).squeeze()
        if len(loc.shape) == 0:
            # case where the single value array is made (one frame skip)
            # the array like that does not work with len function, so this is a work around 
            return [loc.item()]
        return loc
    
    
    def __unwrap_filenames_and_subarrays(path, name):
            with open(path, 'r') as csv:
                lines = csv.readlines()
            # deleting a bad character that is not taken well by numpy
            # the implementation ran out of hand, but this should still work, albeit slower
            lines[0] = lines[0].replace("#", '')
            for line in lines:
                num = line.count(',')
                if num !=3:
                    print(path)
                    print(name)
                    print(line)
                    raise Exception("BAD CSV FILE")
            buffer = StringIO(''.join(lines))
            array_structured = np.genfromtxt(buffer, delimiter=',',names=True)
            array_structured.sort(order = ["cell", "frame"])
            array = structured_to_unstructured(array_structured)
            unique_ids, positions = np.unique(array[:,0], return_index=True)
            cell_arrays = np.split(array[:, 1:], positions[1:])
            chip_id, video_id = name.split('-')
            for i in range(len(cell_arrays)):
                loc = __check_for_discontinuities(cell_arrays[i])
                if len(loc)>0:
                    print(f"Time discontinuity identified at chip {chip_id}, video {video_id}, cell {unique_ids[i]}! Analysis might be incorrect")
                    print(f"discontinuity locations:\n{loc}")
            return cell_arrays, chip_id, video_id, unique_ids
    

    try: 
        iter(paths)
        cells = []
        for path, name in zip(paths, names):
            cell_arrays, chip_id, video_id, cell_ids = __unwrap_filenames_and_subarrays(path, name)
            for array, cell_id in zip(cell_arrays, cell_ids):
                cells.append(Cell(array, chip_id, video_id, cell_id))        
    except TypeError:
        if type(paths) is str:
            cell_arrays, chip_id, video_id = __unwrap_filenames_and_subarrays(paths, names)
            for array in cell_arrays:
                cells.append(Cell(array, chip_id, video_id))
        else:
            raise TypeError("paths and names must both be either iterable or string type not recognized")
    # return the cells unpacked from the list, the tuple syntax is a necessary; quirck of the language    
    return (*cells,)

def moving_average(a, n=3):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

def compute_msd(x, y):
    # No time lag cut accounted for here, so last few tau might be with a lot of noise
    n = len(x)
    msd = []
    for s in range(1, n):
        dx = x[s:] - x[:-s]
        dy = y[s:] - y[:-s]
        msd.append(np.mean(dx**2+dy**2))
    time_lags = 0.0333 * np.arange(1, n)
    return msd, time_lags

def select_cells(cells, chipid, vidid = None, cellid = None):
    selected = []
    if vidid is not None:
        for cell in cells:
            if cell.video_id != vidid:
                continue
            if cell.chip_id != chipid:
                continue
            selected.append(cell)
    else:
        for cell in cells:
            if cell.chip_id != chipid:
                continue
            selected.append(cell)
    
    if cellid is None:
        return selected
    else:
        for cell in selected:
            if cell.cell_id == cellid:
                return cell
        raise ValueError("cell not found")
window_length = 13
polyorder = 3

# Class
class Cell:
    def __init__(self, array, chip_id, video_id, cell_id):
        self.array = array
        self.x_px = array[:,1].T
        self.y_px = array[:,2].T
        # scale by 0.0333 s per frame
        self.time = array[:,0].T * 0.0333
        self.dt = np.diff(self.time)
        # scale by px per um
        self.x = array[:,1].T / 3.13
        self.y = array[:,2].T / 3.13
        # essentially vectors/edges
        self.dx = np.diff(self.x)
        self.dy = np.diff(self.y)
        # savgol filter smoothing
        self.x_smooth = savgol_filter(self.x_px, window_length=window_length, polyorder=polyorder)
        self.y_smooth = savgol_filter(self.y_px, window_length=window_length, polyorder=polyorder)
        self.smoothed_path = np.column_stack((self.x_smooth, self.y_smooth))
        # for sorting
        self.starting_frame = array[:,0][0]
        self.chip_id = chip_id
        self.video_id = video_id
        self.cell_id = cell_id
        # computed values for analysis
        self.msd, self.time_lags = compute_msd(self.x, self.y)
        self.instantaneous_angles = np.arctan2(self.dy, self.dx)
        self.angles_change = np.diff(np.unwrap(self.instantaneous_angles))
        self.angle_change_rate = self.angles_change / self.dt[1:]
        self.mean_directional_change_rate = np.mean(self.angle_change_rate)
        self.distances = self.compute_edge_distances()
        self.net_distance = self.compute_net_distance()
        self.tot_distance = np.sum(self.distances)
        self.confinement_ratio = self.net_distance/self.tot_distance
        self.instantaneous_velocities = self.distances / self.dt
        # values for smoothed paths
        self.smoothed_dx = np.diff(self.x_smooth / 3.13)
        self.smoothed_dy = np.diff(self.y_smooth / 3.13)
        self.smoothed_instantaneous_angles = np.arctan2(self.smoothed_dy, self.smoothed_dx)
        self.smoothed_angles_change = np.diff(np.unwrap(self.smoothed_instantaneous_angles))
        self.smoothed_distances = np.linalg.norm(np.diff(np.column_stack([self.x_smooth, self.y_smooth]), axis=0) , axis=1, ord=2)

    def compute_edge_distances(self):
        diffs = np.diff(np.column_stack([self.x, self.y]), axis=0)
        distances = np.linalg.norm(diffs, axis=1, ord=2)
        return distances

    def compute_net_distance(self):
        point_0 = np.array((self.x[0], self.y[0]))
        point_1 = np.array((self.x[-1], self.y[-1]))
        temp = point_1-point_0
        distance = np.sqrt(np.dot(temp.T, temp))
        return distance    