from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Vehicle:
    empty_mass: float = 2.0
    gravity: float = 3.71
    inertia: tuple = (0.041, 0.045, 0.077)
    arm_radius: float = 0.28
    thrust_coefficient: float = 1.2e-5
    reaction_coefficient: float = 0.018
    max_speed: float = 650.0
    motor_time: float = 0.045
    thrust_scale: float = 1.0


@dataclass(frozen=True)
class Route:
    period: float = 120.0
    x_radius: float = 60.0
    y_radius: float = 28.0
    z_base: float = 20.0
    z_rise: float = 7.0
    z_ripple: float = 2.0
    yaw: float = 0.0


@dataclass(frozen=True)
class Transfer:
    load: tuple = (0.0, 15.0)
    unload: tuple = (50.0, 65.0)
    payload_fraction: float = 0.30
    load_shape: int = 3
    unload_shape: int = 4


@dataclass(frozen=True)
class Sensors:
    position_std: float = 0.006
    angle_std: float = 0.0009
    gyro_std: float = 0.006
    acceleration_std: float = 0.025
    acceleration_bias: float = 0.0
    rotor_speed_std: float = 0.8
    velocity_filter_time: float = 0.18


@dataclass(frozen=True)
class Gains:
    position_lambda: tuple = (0.65, 0.65, 0.80)
    position_k: tuple = (0.75, 0.75, 0.90)
    position_gamma: tuple = (0.30, 0.30, 0.48)
    position_epsilon: tuple = (0.30, 0.30, 0.30)
    attitude_lambda: tuple = (6.0, 6.0, 4.0)
    attitude_k: tuple = (6.0, 6.0, 4.0)
    attitude_gamma: tuple = (1.1, 1.1, 0.6)
    attitude_epsilon: tuple = (0.30, 0.30, 0.30)
    attitude_filter_frequency: float = 8.0
    tilt_max_deg: float = 30.0
    collective_min: float = 0.25
    collective_fraction: float = 0.86
    fixed_mass: float = 2.30


@dataclass(frozen=True)
class ObserverDesign:
    mass_bounds: tuple = (1.75, 3.25)
    thrust_bounds: tuple = (5.5, 14.0)
    decay: float = 0.65
    flow_scale: float = 1.5
    matrix_floor: float = 0.08
    decay_margin: float = 0.035
    initial_mass: float = 2.30
    initial_flow: float = 0.0


@dataclass(frozen=True)
class Run:
    dt: float = 0.02
    cycles: int = 3
    seed: int = 8282
    initial_position_error: tuple = (0.45, -0.35, 0.30)
    initial_velocity_error: tuple = (0.08, -0.06, 0.05)
    initial_rpy: tuple = (0.04, -0.03, 0.0)
    initial_omega: tuple = (0.0, 0.0, 0.0)
    perfect_motion: bool = False


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    transfer: Transfer = Transfer()
    vehicle: Vehicle = Vehicle()
    sensors: Sensors = Sensors()


NOMINAL = Scenario("nominal", "30% payload, 15 s load Beta(3,3) and unload Beta(4,4)")
SCENARIOS = (
    NOMINAL,
    replace(NOMINAL, name="heavy_payload", description="50% payload",
            transfer=replace(NOMINAL.transfer, payload_fraction=0.50)),
    replace(NOMINAL, name="fast_transfer", description="7.5 s Beta(4,4) transfers",
            transfer=replace(NOMINAL.transfer, load=(3.75, 11.25), unload=(53.75, 61.25),
                             load_shape=4, unload_shape=4)),
    replace(NOMINAL, name="accel_bias", description="+0.20 m/s² accelerometer bias",
            sensors=replace(NOMINAL.sensors, acceleration_bias=0.20)),
    replace(NOMINAL, name="thrust_scale", description="Actual thrust coefficient +10%",
            vehicle=replace(NOMINAL.vehicle, thrust_scale=1.10)),
    replace(NOMINAL, name="slow_motors", description="Motor time constant 0.15 s",
            vehicle=replace(NOMINAL.vehicle, motor_time=0.15)),
)
MODE_LABELS = {"fixed": "Fixed mass", "lmi": "LMI observer", "true": "True mass"}
