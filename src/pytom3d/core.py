from typing import List, Tuple, Dict
import numpy as np
from numpy import cos, sin
from matplotlib.path import Path
from matplotlib import pyplot as plt
from shapely import MultiPoint, concave_hull
from scipy.interpolate import bisplrep, bisplev
import json
import h5py
from pytom3d.util import update
from pytom3d.scan import Scan

class Topography:

    def __init__(self, name: str = "unnamed") -> None:
        """
        Initialize the Cloud instance.

        Parameters
        ----------
        name : str, optional
            The name of the instance, by default "unnamed".

        Returns
        -------
        None
        """
        self.name = name
        self.file_path = None
        self.P = None
        self.unc = None
        self.N = None
        self.m = None
        self.M = None
        self.D = None
        self.G = None
        self.a = None
        self.history_ = []

        self.U = None
        self.S = None
        self.Vt = None

        self.hull = None
        self.regressor = None

    def read(self, file_path: str, reader: callable, **reader_args):
        """
        Read data from file.

        Parameters
        ----------
        file_path : str
            The path to the file.
        reader : callable
            A callable pandas reader function to read data from the file.
        **reader_args
            Additional arguments to pass to the reader.

        Returns
        -------
        None
        """
        self.file_path = file_path
        self.P = reader(self.file_path, **reader_args)

        try:
            self.P = reader(self.file_path, **reader_args).to_numpy(dtype=np.float64)
        except:
            pass

        self.cardinality()
        self.edges()
        self.centroid()

    def make_grid(self, x_bounds: List[float], y_bounds: List[float],
             x_res: int = 10, y_res: int = 10) -> None:
        """
        Initializes the grid within specified x and y bounds with given resolution.

        Parameters
        ----------
        x_bounds : list of float
            The bounds for the x-axis [x_min, x_max].
        y_bounds : list of float
            The bounds for the y-axis [y_min, y_max].
        x_res : int, optional
            The resolution of the grid along the x-axis (default is 10).
        y_res : int, optional
            The resolution of the grid along the y-axis (default is 10).

        Notes
        -----
        z-value is initialli set to zero.

        Returns
        -------
        None
        """
        x, y = np.meshgrid(np.linspace(x_bounds[0], x_bounds[1], x_res),
                            np.linspace(y_bounds[0], y_bounds[1], y_res))
        x = x.flatten()
        y = y.flatten()
        z = np.zeros(shape=x.shape)
        self.P = np.vstack([x,y,z]).T
        self.cardinality()
        self.edges()
        self.centroid()

    def add_points(self, fxy: callable, std_noise=None) -> None:
        """
        Adds a function-generated z-coordinate to the grid points.

        Parameters
        ----------
        fxy : callable
            A function that takes x and y coordinates and returns z.
        std_noise : float or None, optional
            Standard deviation of Gaussian noise to be added to z (default is None).

        Returns
        -------
        None
        """
        self.P[:, 2] = fxy(self.P[:, 0], self.P[:, 1])
        if std_noise is not None:
            self.P[:, 2] += np.random.normal(loc=0,
                                             scale=std_noise, size=self.P.shape[0])
        self.cardinality()
        self.edges()
        self.centroid()

    def mask_points(self, vertices: List[List]) -> None:
        """
        Retain only the points whose (x, y) coordinates lie inside a polygon.

        The polygon is defined by an ordered sequence of vertices in the
        two-dimensional plane. The z-coordinate, if present, is ignored when
        evaluating point inclusion.

        Parameters
        ----------
        vertices : list of list
            Ordered polygon vertices as ``[[x0, y0], [x1, y1], ...]``. The
            polygon is implicitly closed, so the first vertex does not need to
            be repeated at the end.
        Returns
                -------
                None
        """
        polygon = Path(vertices)
        mask = polygon.contains_points(self.P[:, [0, 1]])
        self.P = self.P[mask]

        self.cardinality()
        self.edges()
        self.centroid()

    def get_topography(self, x, y, z, unc: np.ndarray = None):
        """
        Set the topography data for the object.

        This method sets the topography data for the object by updating the
        'P' attribute with the provided x, y, and z coordinates. It also
        updates the uncertainty information if provided. Additionally, it
        calculates and updates the cardinality, edges, and centroid attributes.

        Parameters
        ----------
        x : np.ndarray
            X-coordinates of the data points.
        y : np.ndarray
            Y-coordinates of the data points.
        z : np.ndarray
            Z-coordinates of the data points.
        unc : np.ndarray, optional
            Uncertainty information associated with the data points, by default None.

        Returns
        -------
        None
        """
        self.P = np.vstack([x, y, z]).T
        self.unc = unc
        self.cardinality()
        self.edges()
        self.centroid()

    def cardinality(self):
        """
        Update the cardinality attribute based on the number of data points.

        This method calculates and updates the 'N' attribute, representing
        the cardinality (number of data points) of the object.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.N = self.P.shape[0]

    def edges(self) -> None:
        """
        Update the minimum and maximum values along each dimension.

        Returns
        -------
        None
        """
        self.m = self.P.min(axis=0)
        self.M = self.P.max(axis=0)
        self.D = np.abs(self.M - self.m)

    def centroid(self) -> None:
        """
        Update the centroid of the data.

        Returns
        -------
        None
        """
        self.G = self.P.sum(axis=0)/self.N

    @update
    def filter_points(self, indices: np.ndarray) -> List[Tuple]:
        """
        Filter points by index.

        Parameters
        ----------
        indices : np.ndarray
            The vector of indices of the points that are kept in the cloud.

        Returns
        -------
        List[Tuple]
            A list containing information about the filtering event.

        """
        self.P = self.P[indices, :]
        return [(len(self.history_), self.filter_points.__name__), ("indices", indices)]

    def pick_points(self, axis: int, loc: float, tol: float = 1e-3) -> Tuple[np.ndarray]:
        """
        Pick points based on proximity to a specified location along a given axis.

        Parameters
        ----------
        axis : int
            The axis along which to pick points. 0 for x-axis, 1 for y-axis.
        loc : float
            The location along the specified axis to which points are compared.
        tol : float, optional
            The tolerance value for proximity. Default is 1e-3.

        Returns
        -------
        picked_locs : array_like
            Array of locations of the picked points.
        picked_coords : array_like
            Array of coordinates (along the other axis) of the picked points.
        picked_values : array_like
            Array of values of the picked points.

        """
        assert axis < 2

        pick = np.where((np.abs(self.P[:, axis] - loc) < tol))[0]
        picked_points = self.P[pick]
        sorted_index = np.argsort(picked_points[:, 1-axis])
        picked_points = picked_points[sorted_index]
        picked_locs = picked_points[:, axis]
        picked_coords = picked_points[:, 1-axis]
        picked_values = picked_points[:, 2]
        try:
            picked_uncertainty = self.unc[pick]
        except:
            picked_uncertainty = np.full(len(pick), None)

        return picked_locs, picked_coords, picked_values, picked_uncertainty
    
    def pick_scans(self, axis: int, loc: float,
                   centre: float = None, lower: float = None, upper: float = None,
                   tol: float = 1e-3) -> Tuple:
        """
        Pick scans based on proximity to specified locations and bounds.

        Parameters
        ----------
        axis : int
            The axis along which to pick scans. 0 for x-axis, 1 for y-axis.
        loc : float
            The location along the specified axis to which points are compared.
        centre : float, optional
            The central location for the bounding box. If provided, `lower` and `upper`
            must also be provided. Default is None.
        lower : float, optional
            The lower bound for the bounding box. Used in combination with `centre` and `upper`.
            Default is None.
        upper : float, optional
            The upper bound for the bounding box. Used in combination with `centre` and `lower`.
            Default is None.
        tol : float, optional
            The tolerance value for proximity. Default is 1e-3.

        Returns
        -------
        scans : list of Scan objects
            List of Scan objects picked based on the specified conditions.

        """
        _, picked_coords, _, _ = self.pick_points(axis, loc, tol)

        upper_bound = centre + upper
        lower_bound = centre - lower

        pick_up = np.where((np.abs(picked_coords - upper_bound) < tol))[0]
        pick_lo = np.where((np.abs(picked_coords - lower_bound) < tol))[0]
        pick_be = np.where((picked_coords < upper_bound) & (picked_coords > lower_bound))[0]

        pick = np.concatenate([pick_up, pick_lo, pick_be])

        print(pick_up, pick_lo, pick_be, pick)

        scans = []
        for p in pick:
            print(picked_coords[p])
            l, c, v, u = self.pick_points(1-axis, picked_coords[p], tol)
            s = Scan()
            s.load_data(c, v, u)
            scans.append(s)
            #! using a factory patter in Scan constructor would be more elegant
        return scans

    @update
    def translate(self, v: np.ndarray = np.array([0, 0, 0]), aux: bool = False) -> List[Tuple]:
        """
        Translate the data points by the given vector.

        Parameters
        ----------
        v : np.ndarray, optional
            The translation vector, by default np.array([0, 0, 0]).
        aux : bool, optional
            If True, indicates an auxiliary translation, by default False.

        Returns
        -------
        List[Tuple]
            A list containing information about the translation event.

        """
        self.P += v
        return [(len(self.history_), self.translate.__name__), ("vector", v)]


    @update
    def to_centroid(self, axis=(0, 1, 2)) -> np.ndarray:
        """
        Translate the point cloud to its centroid along selected axes.

        Parameters
        ----------
        axis : int or tuple of int, optional
            Axes along which to centre the point cloud.

        Returns
        -------
        np.ndarray
            Applied translation vector.
        """
        axis = np.atleast_1d(axis)
        v = np.zeros(3)
        v[axis] = -self.G[axis]
        self.translate(v)
        return [(len(self.history_), self.to_centroid.__name__), ("axis", axis)]


    @update
    def rotate(self, t_deg: np.ndarray = np.array([0., 0., 0.]), rot_mat: np.ndarray = None) -> List[Tuple]:
        """
        Rotate the data points about the origin.

        Parameters
        ----------
        t_deg : np.ndarray, optional
            The rotation angles in degrees around x, y, and z axes,
            by default np.array([0., 0., 0.]).
        rot_mat : np.ndarray, optional
            Custom rotation matrix. If provided, `t_deg` will be ignored,
            by default None.

        Returns
        -------
        List[Tuple]
            A list containing information about the rotation event.

        """
        t = np.deg2rad(t_deg)

        rx = np.array([[1, 0, 0],
                      [0, cos(t[0]), sin(t[0])],
                      [0, -sin(t[0]), cos(t[0])]])

        ry = np.array([[cos(t[1]), 0, sin(t[1])],
                      [0, 1, 0],
                      [-sin(t[1]), 0, cos(t[1])]])

        rz = np.array([[cos(t[2]), sin(t[2]), 0],
                      [-sin(t[2]), cos(t[2]), 0],
                      [0, 0, 1]])

        R = np.matmul(np.matmul(rx, ry), rz)
        if rot_mat is not None:
            R = rot_mat
        self.P = np.matmul(self.P, R)
        return [(len(self.history_), self.rotate.__name__), ("angles", t_deg), ("rot_mat", R)]

    def rotate_about_centre(self, c: np.ndarray = np.array([0., 0., 0.]),
               t_deg: np.ndarray = np.array([0., 0., 0.]), rot_mat: np.ndarray = None) -> List[Tuple]:
        """
        Rotate the data points about a specified center. Wraps translate and rotate.

        Parameters
        ----------
        c : np.ndarray, optional
            The center of rotation, by default np.array([0., 0., 0.]).
        t_deg : np.ndarray, optional
            The rotation angles in degrees around x, y, and z axes,
            by default np.array([0., 0., 0.]).
        rot_mat : np.ndarray, optional
            Custom rotation matrix. If provided, `t_deg` will be ignored,
            by default None.

        Returns
        -------
        List[Tuple]
            A list containing information about the rotation event.
        """
        self.translate(c)
        self.rotate(t_deg, rot_mat)
        self.translate(np.array([-h for h in c]))

    @update
    def flip(self, v: np.ndarray = np.array([1., 1., 1.])) -> List[Tuple]:
        """
        Flip the data points along each axis.

        Parameters
        ----------
        v : np.ndarray, optional
            The scaling factors along each axis, by default np.array([1., 1., 1.]).

        Returns
        -------
        List[Tuple]
            A list containing information about the flip event.

        """
        self.P *= v
        return [(len(self.history_), self.flip.__name__), ("flip", v)]

    @update
    def cut(self, ax: str = None, lo: float = -np.inf, up: float = np.inf,
            tol=1e-8, out=False) -> None:
        """
        Cut data points along a specified axis within a given range.

        Parameters
        ----------
        ax : str, optional
            The axis to cut along (choose from 'x', 'y', 'z'), by default None.
        lo : float, optional
            The lower bound for cutting, by default -np.inf.
        up : float, optional
            The upper bound for cutting, by default np.inf.
        tol : float, optional
            The tolerance for considering values close to bounds, by default 1e-8.
        out : bool, optional
            If True, keep the points outside the specified range, by default False.

        Returns
        -------
        List[Tuple]
            A list containing information about the cut event.

        Raises
        ------
        KeyError
            If the specified axis is not valid.
        ValueError
            If the resulting cloud has no points after cutting.

        """
        ax2id = {"x": 0, "y": 1, "z": 2}
        try:
            iax = ax2id[ax]
        except KeyError as KE:
            raise KeyError("Axis is not valid") from KE

        c1 = np.where((self.P[:, iax] > lo) & (self.P[:, iax] < up))[0]
        # c2 = np.where(np.isclose(self.P[:, iax], lo, atol=tol))[0]
        # c3 = np.where(np.isclose(self.P[:, iax], up, atol=tol))[0]
        # met = np.concatenate([c1, c2, c3])
        met = c1
        if out:
            met = np.array(list(set(range(0, self.N)) - set(met)))

        self.P = self.P[met]
        self.N = self.P.shape[0]
        if self.P.shape[0] == 0:
            raise ValueError("The cloud has no points.")
        else:
            return [(len(self.history_), self.cut.__name__), ("axis", ax),
                    ("lo", lo),
                    ("up", up),
                    ("exterior", out)]

    @update
    def cut_box(self,
                xmin: float = -np.inf, xmax: float = np.inf,
                ymin: float = -np.inf, ymax: float = np.inf,
                zmin: float = -np.inf, zmax: float = np.inf,
                out: bool = False) -> None:
        """
        Cut data points using an axis-aligned bounding box.

        Parameters
        ----------
        xmin, xmax : float, optional
            Lower and upper x bounds.
        ymin, ymax : float, optional
            Lower and upper y bounds.
        zmin, zmax : float, optional
            Lower and upper z bounds.
        out : bool, optional
            If False (default), keep points inside the box.
            If True, keep points outside the box.

        Returns
        -------
        list[tuple]
            Information about the cut event.

        Raises
        ------
        ValueError
            If the resulting cloud has no points.
        """
        inside = (
            (self.P[:, 0] >= xmin) & (self.P[:, 0] <= xmax) &
            (self.P[:, 1] >= ymin) & (self.P[:, 1] <= ymax) &
            (self.P[:, 2] >= zmin) & (self.P[:, 2] <= zmax)
        )

        if out:
            mask = ~inside
        else:
            mask = inside

        self.P = self.P[mask]
        self.N = self.P.shape[0]

        if self.N == 0:
            raise ValueError("The cloud has no points.")

        return [
            (len(self.history_), self.cut_box.__name__),
            ("xmin", xmin),
            ("xmax", xmax),
            ("ymin", ymin),
            ("ymax", ymax),
            ("zmin", zmin),
            ("zmax", zmax),
            ("exterior", out),
        ]

    @update
    def svd(self) -> List[Tuple]:
        """
        Perform Singular Value Decomposition (SVD) on the data points.

        Returns
        -------
        List[Tuple]
            A list containing information about the SVD event.

        Notes
        -----
        The SVD decomposes the data matrix into three matrices U, S, and V,
        such that P = U * S * V^T.

        """
        self.U, self.S, self.Vt = np.linalg.svd(self.P)
        return [(len(self.history_), self.svd.__name__),
                ("U", self.U),
                ("V", self.Vt),
                ("S", self.S),
                ("det_S", np.linalg.det(self.Vt))]

    def rotate_by_svd(self) -> None:
        """
        Rotate the data points using Singular Value Decomposition (SVD).
 
        Wraps translate and rotate via `rotate_about_centre`.

        This method applies rotation to the data points based on the results
        obtained from Singular Value Decomposition (SVD). It uses the `rotate_about_centre`
        method to perform the rotation.

        The rotation is achieved by specifying the rotation matrix as `Vt` obtained
        from the SVD, and the center of rotation (`G`) is set as the negative of the
        centroid of the data points.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.rotate_about_centre(-self.G, rot_mat=self.Vt)


    def concave_hull(self, ratio: float = 0.1, preview: bool = False) -> np.ndarray:
        """
        Compute the concave hull of the topography projected onto the xy-plane.

        Parameters
        ----------
        ratio : float, optional
            Hull ratio between 0 and 1, by default 0.1.
        preview : bool, optional
            Display the point cloud and hull boundary, by default False.

        Returns
        -------
        np.ndarray
            Ordered hull vertices with shape (n, 2).
        """
        hull = concave_hull(MultiPoint(self.P[:, :2]), ratio=ratio)

        if hull.geom_type != "Polygon" or hull.is_empty:
            raise ValueError("The point cloud does not define a valid polygon.")

        self.hull = np.asarray(hull.exterior.coords)

        if preview:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots()
            ax.scatter(*self.P[:, :2].T, s=2, c="grey")
            ax.plot(*self.hull.T, c="red", lw=1.5)
            ax.set(xlabel="x", ylabel="y", title=f"Concave hull — ratio = {ratio:g}", aspect="equal")
            plt.show()

        return self.hull

    @update
    def detect_outliers(self, k: int = 12, threshold: float = 4., tol: float = 1e-8,
                        preview: bool = False, remove: bool = False) -> np.ndarray:
        """
        Detect outliers using the local median absolute deviation.

        Parameters
        ----------
        k : int, optional
            Number of nearest spatial neighbours.
        threshold : float, optional
            Threshold for outlier detection.
        tol : float, optional
            Minimum local scale, in height units.
        preview : bool, optional
            Display detected outliers.

        Returns
        -------
        np.ndarray
            Boolean mask identifying outliers.
        """
        from scipy.spatial import cKDTree

        xy, z = self.P[:, :2], self.P[:, 2]

        if not 1 <= k < len(z):
            raise ValueError("Invalid number of neighbours.")
        if not np.isfinite(self.P).all():
            raise ValueError("The point cloud contains invalid values.")
        if not np.isfinite(threshold) or not np.isfinite(tol) or threshold <= 0 or tol <= 0:
            raise ValueError("Threshold and tolerance must be finite and positive.")

        tree = cKDTree(xy)
        _, indices = tree.query(xy, k=k+1)
        indices = np.array([row[row != i][:k] for i, row in enumerate(indices)])

        neighbours = z[indices]
        median = np.median(neighbours, axis=1)
        mad = np.median(np.abs(neighbours - median[:, None]), axis=1)
        scale = np.maximum(1.4826 * mad, tol)
        outliers = np.abs(z - median) > threshold * scale

        if preview:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots()
            ax.scatter(*xy[~outliers].T, s=3, c="grey", label="Retained")
            ax.scatter(*xy[outliers].T, s=10, c="red", label="Outliers")
            ax.set(xlabel="x", ylabel="y", aspect="equal")
            ax.set_title(f"Outliers: {outliers.sum()} ({100*outliers.mean():.2f}%)")
            ax.legend()
            plt.show()

        if remove and outliers.any():
            if outliers.all():
                raise ValueError("All points have been classified as outliers.")
            self.filter_points(~outliers)

        return [(len(self.history_), self.detect_outliers.__name__, ("k", k), ("threshold", threshold), ("tol", tol))]


    def history(self):
        """
        Print the event history.

        Prints each recorded event in the history list, displaying key-value pairs.

        Returns
        -------
        None

        Notes
        -----
        Each event is separated by a line of dashes for better readability.
        """
        for h in self.history_:
            print("-------------------------------------------------------")
            for k in h.keys():
                print( k, h[k])
            print("-------------------------------------------------------")

    def export(self, path_to_file: str, filename: str, extension: str = ".csv", delimiter: str = ",") -> None:
        """
        Export the grid points to a file in CSV format.

        Parameters
        ----------
        path_to_file : str
            The path to the directory where the file will be saved.
        filename : str
            The name of the file (without extension).
        extension : str, optional
            The file extension (default is ".csv").
        delimiter : str, optional
            The delimiter used in the CSV file (default is ",").

        Returns
        -------
        None

        """
        np.savetxt(path_to_file + filename + extension, self.P, delimiter=delimiter)

    def export_h5(self, filename: str, dataset: str, overwrite: bool = False, data: np.ndarray = None) -> None:
        """
        Export point cloud coordinates or a custom array to an HDF5 dataset.

        Parameters
        ----------
        filename : str
            Path to the HDF5 file.
        dataset : str
            Internal HDF5 dataset path.
        overwrite : bool, optional
            Allow replacement of an existing dataset.
        data : np.ndarray, optional
            Array to export. If None, the point cloud coordinates
            stored in self.P are exported.

        Raises
        ------
        ValueError
            If the dataset already exists and overwrite is False.
        """
        with h5py.File(filename, "a") as f:
            if dataset in f:
                if not overwrite:
                    raise ValueError(f"Dataset {dataset} already exists.")
                del f[dataset]
            f.create_dataset(dataset, data=self.P if data is None else data)
            
    def fit(self, regressor, **args: Dict) -> None:
        """
        Fit a regressor to the data.

        Parameters
        ----------
        regressor : sklearn regressor class or callable
            The regressor to be used for fitting. If a sklearn regressor class is provided,
            it is instantiated and fitted to the data. If a callable (e.g., a spline function)
            is provided, it is used directly for fitting.

        **args : additional keyword arguments
            Additional arguments to be passed to the regressor constructor if using a sklearn regressor class.

        Notes
        -----
        This method first tries to fit the provided regressor to the data using the sklearn API.
        If an AttributeError occurs (indicating that the regressor doesn't have a 'fit' method),
        it assumes that a callable (e.g., a spline function) is provided and uses it directly for fitting.

        Returns
        -------
            None

        Examples
        --------
        # Example 1: Fit a linear regression model
        model.fit(LinearRegression())

        # Example 2: Fit a custom spline function
        model.fit(scipy.bisplrep, **args)

        """
        try:
            self.regressor = regressor
            self.regressor.fit(self.P[:,0:2], self.P[:,2])
        except AttributeError:
            print("Using SPLINES.")
            self.regressor = regressor(self.P[:, 0], self.P[:, 1], self.P[:, 2], **args)

    def pred(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values for input data.

        Parameters
        ----------
        X : np.ndarray
            Input data for prediction.

        Returns
        -------
        np.ndarray
            If using a sklearn regressor, returns a tuple containing the predicted values and their standard deviations.
            If using a callable (e.g., a spline function), returns an array of predicted values.

        Notes
        -----
        If an exception occurs during prediction, it assumes that a callable regressor is provided,
        and uses it directly for prediction.

        """
        try:
            return self.regressor.predict(X, return_std=True)
        except:
            return np.array([bisplev(k[0], k[1], self.regressor) for k in X])

    def pipeline(self, file_path: str) -> None:
        """
        Execute a sequence of point-cloud processing operations.

        Parameters
        ----------
        file_path : str
            Path to the JSON processing history.
        """
        with open(file_path, "r") as f:
            history = json.load(f)

        for event in history:
            name = event["method"]
            method = getattr(self, name, None)

            if name.startswith("_") or not callable(method):
                raise ValueError(f"Invalid processing method: {name}")

            method(**event.get("kwargs", {}))

    def suggest_gpr_parameters(self, sigma: float = 0.002, eps: float = 1e-8, decimals: int = 6) -> None:
        """
        Suggest initial Gaussian process regression hyperparameters.

        Parameters
        ----------
        sigma : float, optional
            Initial noise standard deviation.
        eps : float, optional
            Lower limit for the signal variance.
        decimals : int, optional
            Decimal precision for identifying unique grid coordinates.
        """
        C = max(eps, np.var(self.P[:, 2]) - sigma**2)
        dx = np.median(np.diff(np.unique(np.round(self.P[:, 0], decimals))))
        dy = np.median(np.diff(np.unique(np.round(self.P[:, 1], decimals))))
        print(self.name)
        print(f"Spacing: dx = {dx:.6f}, dy = {dy:.6f}")
        print(f'"constant_value": {C:.6e},')
        print(f'"length_scale": [{3 * dx:.6f}, {3 * dy:.6f}],')
        print(f'"noise_level": {sigma**2:.6e},')
        print()

    def __len__(self):
        return self.P.shape[0]

    def __repr__(self):
        s_name = f"NAME: {self.name}\n"
        s_len = f"LEN: {self.N}\n"
        s_min = f"MIN: {self.m}\n"
        s_max = f"MAX: {self.M}\n"
        s_dim = f"DIM: {self.D}\n"
        s_g = f"G: {self.G}\n"
        s_ = f"{self.P}\n"
        return s_name+s_len+s_min+s_max+s_dim+s_g+s_

    def __add__(self, topography):
        """
        Concatenate the points of the current grid with the points of another topography.

        Parameters
        ----------
        topography : Grid
            Another instance of the Grid class whose points will be concatenated with the current grid.

        Returns
        -------
        None

        """
        self.P = np.concatenate([self.P, topography.P])
