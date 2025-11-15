"""
Highway Environment for Self-Driving Car Simulation
Implements a 2D continuous control environment with lane-keeping and overtaking tasks
"""

import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, List, Optional, Dict
import math

class HighwayEnv(gym.Env):
    """
    Custom Highway Environment for autonomous driving with RL
    
    State Space: [car_x, car_y, car_velocity, car_angle, lane_deviation, 
                  distance_to_nearest_vehicle, angle_to_nearest_vehicle,
                  relative_velocity, left_lane_free, right_lane_free]
    
    Action Space: [steering, acceleration] (continuous)
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}
    
    def __init__(self, render_mode: Optional[str] = None, num_lanes: int = 3):
        super().__init__()
        
        # Environment parameters
        self.screen_width = 1200
        self.screen_height = 800
        self.num_lanes = num_lanes
        self.lane_width = 80
        self.road_width = self.num_lanes * self.lane_width
        self.road_offset = (self.screen_width - self.road_width) // 2
        
        # Car parameters
        self.car_width = 40
        self.car_height = 70
        self.max_speed = 15.0
        self.min_speed = 5.0
        self.max_steering = 0.3
        self.max_acceleration = 2.0
        
        # Other vehicles parameters
        self.num_other_vehicles = 5
        self.other_vehicle_speed_range = (4.0, 12.0)
        
        # State and action spaces
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.inf, 0, -np.pi, -self.lane_width, 
                         0, -np.pi, -self.max_speed, 0, 0]),
            high=np.array([np.inf, np.inf, self.max_speed, np.pi, self.lane_width,
                          self.screen_height, np.pi, self.max_speed, 1, 1]),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        
        # Rendering
        self.render_mode = render_mode
        self.screen = None
        self.clock = None
        
        # Episode tracking
        self.max_episode_steps = 1000
        self.current_step = 0
        
        # Metrics
        self.total_distance = 0.0
        self.total_lane_deviation = 0.0
        self.collision_count = 0
        self.overtake_count = 0
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        # Reset agent car in the middle lane
        middle_lane = self.num_lanes // 2
        self.car_x = self.road_offset + middle_lane * self.lane_width + self.lane_width // 2
        self.car_y = self.screen_height - 150
        self.car_velocity = 8.0
        self.car_angle = 0.0
        
        # Reset other vehicles
        self.other_vehicles = []
        for i in range(self.num_other_vehicles):
            lane = np.random.randint(0, self.num_lanes)
            x = self.road_offset + lane * self.lane_width + self.lane_width // 2
            y = np.random.uniform(50, self.screen_height - 200)
            velocity = np.random.uniform(*self.other_vehicle_speed_range)
            self.other_vehicles.append({
                'x': x, 'y': y, 'velocity': velocity, 
                'width': self.car_width, 'height': self.car_height
            })
        
        # Reset metrics
        self.current_step = 0
        self.total_distance = 0.0
        self.total_lane_deviation = 0.0
        self.collision_count = 0
        self.overtake_count = 0
        
        return self._get_observation(), {}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self.current_step += 1
        
        # Parse action
        steering = np.clip(action[0], -1, 1) * self.max_steering
        acceleration = np.clip(action[1], -1, 1) * self.max_acceleration
        
        # Update car state
        self.car_angle += steering
        self.car_angle = np.clip(self.car_angle, -np.pi/4, np.pi/4)
        
        self.car_velocity += acceleration * 0.1
        self.car_velocity = np.clip(self.car_velocity, self.min_speed, self.max_speed)
        
        # Update position
        self.car_x += self.car_velocity * np.sin(self.car_angle)
        self.car_y -= self.car_velocity * np.cos(self.car_angle)
        
        # Keep car on road
        self.car_x = np.clip(self.car_x, 
                            self.road_offset + self.car_width // 2,
                            self.road_offset + self.road_width - self.car_width // 2)
        
        # Update other vehicles
        for vehicle in self.other_vehicles:
            vehicle['y'] += (self.car_velocity - vehicle['velocity'])
            
            # Respawn vehicles that go off screen
            if vehicle['y'] > self.screen_height + 100:
                vehicle['y'] = -100
                lane = np.random.randint(0, self.num_lanes)
                vehicle['x'] = self.road_offset + lane * self.lane_width + self.lane_width // 2
                vehicle['velocity'] = np.random.uniform(*self.other_vehicle_speed_range)
            elif vehicle['y'] < -100:
                vehicle['y'] = self.screen_height + 100
                lane = np.random.randint(0, self.num_lanes)
                vehicle['x'] = self.road_offset + lane * self.lane_width + self.lane_width // 2
                vehicle['velocity'] = np.random.uniform(*self.other_vehicle_speed_range)
        
        # Calculate reward
        reward, collision, terminated = self._calculate_reward()
        
        # Update metrics
        self.total_distance += self.car_velocity
        lane_center = self._get_lane_center()
        self.total_lane_deviation += abs(self.car_x - lane_center)
        
        truncated = self.current_step >= self.max_episode_steps
        
        info = {
            'distance': self.total_distance,
            'avg_lane_deviation': self.total_lane_deviation / max(self.current_step, 1),
            'collision_count': self.collision_count,
            'overtake_count': self.overtake_count
        }
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation"""
        # Lane deviation
        lane_center = self._get_lane_center()
        lane_deviation = self.car_x - lane_center
        
        # Find nearest vehicle
        nearest_vehicle, distance, angle, rel_velocity = self._find_nearest_vehicle()
        
        # Check lane availability
        left_lane_free, right_lane_free = self._check_lane_availability()
        
        observation = np.array([
            self.car_x / self.screen_width,
            self.car_y / self.screen_height,
            self.car_velocity / self.max_speed,
            self.car_angle / (np.pi/4),
            lane_deviation / self.lane_width,
            distance / self.screen_height,
            angle / np.pi,
            rel_velocity / self.max_speed,
            float(left_lane_free),
            float(right_lane_free)
        ], dtype=np.float32)
        
        return observation
    
    def _get_lane_center(self) -> float:
        """Get the center x-coordinate of the current lane"""
        lane_index = int((self.car_x - self.road_offset) / self.lane_width)
        lane_index = np.clip(lane_index, 0, self.num_lanes - 1)
        return self.road_offset + lane_index * self.lane_width + self.lane_width // 2
    
    def _find_nearest_vehicle(self) -> Tuple[Optional[Dict], float, float, float]:
        """Find the nearest vehicle ahead"""
        min_distance = float('inf')
        nearest = None
        
        for vehicle in self.other_vehicles:
            # Only consider vehicles ahead and in neighboring lanes
            if vehicle['y'] < self.car_y:
                distance = math.sqrt((vehicle['x'] - self.car_x)**2 + 
                                   (vehicle['y'] - self.car_y)**2)
                if distance < min_distance:
                    min_distance = distance
                    nearest = vehicle
        
        if nearest:
            angle = math.atan2(nearest['x'] - self.car_x, 
                             self.car_y - nearest['y'])
            rel_velocity = self.car_velocity - nearest['velocity']
            return nearest, min_distance, angle, rel_velocity
        
        return None, self.screen_height, 0.0, 0.0
    
    def _check_lane_availability(self) -> Tuple[bool, bool]:
        """Check if left and right lanes are available for lane change"""
        current_lane = int((self.car_x - self.road_offset) / self.lane_width)
        
        left_free = True
        right_free = True
        
        # Check if lanes exist
        if current_lane == 0:
            left_free = False
        if current_lane == self.num_lanes - 1:
            right_free = False
        
        # Check for vehicles in adjacent lanes
        safety_distance = 150
        for vehicle in self.other_vehicles:
            vehicle_lane = int((vehicle['x'] - self.road_offset) / self.lane_width)
            y_distance = abs(vehicle['y'] - self.car_y)
            
            if y_distance < safety_distance:
                if vehicle_lane == current_lane - 1:
                    left_free = False
                elif vehicle_lane == current_lane + 1:
                    right_free = False
        
        return left_free, right_free
    
    def _calculate_reward(self) -> Tuple[float, bool, bool]:
        """Calculate reward and check for termination"""
        reward = 0.0
        collision = False
        terminated = False
        
        # Base reward for staying alive and moving forward
        reward += 0.1
        
        # Speed reward (encourage maintaining good speed)
        target_speed = 12.0
        speed_diff = abs(self.car_velocity - target_speed)
        reward += 0.5 * (1 - speed_diff / self.max_speed)
        
        # Lane keeping reward
        lane_center = self._get_lane_center()
        lane_deviation = abs(self.car_x - lane_center)
        reward += 0.3 * (1 - lane_deviation / (self.lane_width / 2))
        
        # Penalty for excessive steering
        reward -= 0.1 * abs(self.car_angle)
        
        # Check for collisions
        for vehicle in self.other_vehicles:
            if self._check_collision(vehicle):
                collision = True
                reward -= 10.0
                terminated = True
                self.collision_count += 1
                break
        
        # Reward for overtaking (safely passing a vehicle)
        for vehicle in self.other_vehicles:
            if (vehicle['y'] > self.car_y and 
                vehicle['y'] < self.car_y + 50 and
                not collision):
                reward += 2.0
                self.overtake_count += 1
        
        # Penalty for going off road
        if (self.car_x < self.road_offset + self.car_width // 2 or 
            self.car_x > self.road_offset + self.road_width - self.car_width // 2):
            reward -= 5.0
            terminated = True
        
        return reward, collision, terminated
    
    def _check_collision(self, vehicle: Dict) -> bool:
        """Check if car collides with another vehicle"""
        # Simple bounding box collision detection
        car_left = self.car_x - self.car_width / 2
        car_right = self.car_x + self.car_width / 2
        car_top = self.car_y - self.car_height / 2
        car_bottom = self.car_y + self.car_height / 2
        
        vehicle_left = vehicle['x'] - vehicle['width'] / 2
        vehicle_right = vehicle['x'] + vehicle['width'] / 2
        vehicle_top = vehicle['y'] - vehicle['height'] / 2
        vehicle_bottom = vehicle['y'] + vehicle['height'] / 2
        
        # Check for overlap
        return not (car_right < vehicle_left or 
                   car_left > vehicle_right or 
                   car_bottom < vehicle_top or 
                   car_top > vehicle_bottom)
    
    def render(self):
        if self.render_mode is None:
            return None
        
        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
                pygame.display.set_caption("Self-Driving Car - RL Control")
            else:
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
        
        if self.clock is None:
            self.clock = pygame.time.Clock()
        
        # Draw background
        self.screen.fill((50, 150, 50))  # Grass
        
        # Draw road
        pygame.draw.rect(self.screen, (60, 60, 60),
                        (self.road_offset, 0, self.road_width, self.screen_height))
        
        # Draw lane markers
        for i in range(1, self.num_lanes):
            x = self.road_offset + i * self.lane_width
            for y in range(0, self.screen_height, 40):
                pygame.draw.line(self.screen, (255, 255, 255),
                               (x, y), (x, y + 20), 3)
        
        # Draw road edges
        pygame.draw.line(self.screen, (255, 255, 255),
                        (self.road_offset, 0), (self.road_offset, self.screen_height), 5)
        pygame.draw.line(self.screen, (255, 255, 255),
                        (self.road_offset + self.road_width, 0),
                        (self.road_offset + self.road_width, self.screen_height), 5)
        
        # Draw other vehicles
        for vehicle in self.other_vehicles:
            vehicle_rect = pygame.Rect(
                int(vehicle['x'] - vehicle['width'] / 2),
                int(vehicle['y'] - vehicle['height'] / 2),
                int(vehicle['width']),
                int(vehicle['height'])
            )
            pygame.draw.rect(self.screen, (200, 50, 50), vehicle_rect)
            pygame.draw.rect(self.screen, (255, 100, 100), vehicle_rect, 2)
        
        # Draw agent car
        car_surface = pygame.Surface((int(self.car_width), int(self.car_height)), pygame.SRCALPHA)
        pygame.draw.rect(car_surface, (50, 50, 200),
                        (0, 0, int(self.car_width), int(self.car_height)))
        pygame.draw.rect(car_surface, (100, 100, 255),
                        (0, 0, int(self.car_width), int(self.car_height)), 2)
        
        # Rotate car based on angle
        rotated_car = pygame.transform.rotate(car_surface, 
                                              math.degrees(self.car_angle))
        car_rect = rotated_car.get_rect(center=(int(self.car_x), int(self.car_y)))
        self.screen.blit(rotated_car, car_rect)
        
        # Draw info text
        font = pygame.font.Font(None, 30)
        info_texts = [
            f"Speed: {self.car_velocity:.1f} m/s",
            f"Distance: {self.total_distance:.0f} m",
            f"Collisions: {self.collision_count}",
            f"Overtakes: {self.overtake_count}",
            f"Step: {self.current_step}/{self.max_episode_steps}"
        ]
        
        for i, text in enumerate(info_texts):
            text_surface = font.render(text, True, (255, 255, 255))
            self.screen.blit(text_surface, (10, 10 + i * 30))
        
        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )
    
    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None