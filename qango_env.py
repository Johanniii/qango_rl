import numpy as np

class Qango: 
    BOARD_SIZE = 6
    N_ACTIONS = 36
    WIN_LEN = 5
    
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(36, dtype=np.int8)
        self.current_player = 1
        self.last_action = None

    def reset(self):
        """Reset board and return initial state"""
        self.state.fill(0)
        self.current_player = 1
        self.last_action = None
        return self.state.copy()
        
    def get_valid_actions(self):
        """Return list of valid action indices (0..35)"""
        return np.where(self.state == 0)[0].tolist()

    def action_to_pos(self, action):
        """Convert action index to (row, col)"""
        return action // self.BOARD_SIZE, action % self.BOARD_SIZE
    
    def pos_to_action(self, row, col):
        """Convert (row, col) to action index"""
        return row * self.BOARD_SIZE + col

    def _is_winning_move(self, action, player):
        """Check if action creates 5-in-a-row for player (1D-Array, no reshape)"""
        if self.state[action] != player:
            return False
        
        row, col = self.action_to_pos(action)
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        
        for dr, dc in directions:
            count = 1
            
            # Count forward
            r, c = row + dr, col + dc
            while 0 <= r < self.BOARD_SIZE and 0 <= c < self.BOARD_SIZE:
                idx = r * self.BOARD_SIZE + c
                if self.state[idx] != player:
                    break
                count += 1
                r += dr
                c += dc
            
            # Count backward
            r, c = row - dr, col - dc
            while 0 <= r < self.BOARD_SIZE and 0 <= c < self.BOARD_SIZE:
                idx = r * self.BOARD_SIZE + c
                if self.state[idx] != player:
                    break
                count += 1
                r -= dr
                c -= dc
            
            if count >= self.WIN_LEN:
                return True
        
        return False

    def creates_open_fours_old(self, action, player):
        """Check if action creates open fours"""
        row, col = self.action_to_pos(action)
        # check row
        if sum(self.state[row*self.BOARD_SIZE:(row+1)*self.BOARD_SIZE] == player) == 4:
            return True
        # check column
        if sum(self.state[col::self.BOARD_SIZE] == player) == 4:
            return True
        # check diagonal
        if row == col:
            if sum(self.state[::self.BOARD_SIZE + 1] == player) == 4:
                return True
        if row + col == self.BOARD_SIZE - 1:
            if sum(self.state[self.BOARD_SIZE - 1:self.BOARD_SIZE * self.BOARD_SIZE:self.BOARD_SIZE - 1] == player) == 4:
                return True
        return False

    def count_open_fours(self, player):
        """
        Count the number of open fours for the given player.
        """
        count = 0
        # get all 4 in a row for rows, columns and diagonals
        for i in range(self.BOARD_SIZE):
            # rows
            for j in range(self.BOARD_SIZE - self.WIN_LEN + 1):
                window = self.state[i*self.BOARD_SIZE + j:i*self.BOARD_SIZE + j + self.WIN_LEN]
                if sum(window == player) == 4 and sum(window == 0) == 1:
                    count += 1
            # columns
            for j in range(self.BOARD_SIZE - self.WIN_LEN + 1):
                window = self.state[j*self.BOARD_SIZE + i:(j+self.WIN_LEN)*self.BOARD_SIZE + i:self.BOARD_SIZE]
                if sum(window == player) == 4 and sum(window == 0) == 1:
                    count += 1

        # diagonals
        for i in range(self.BOARD_SIZE - self.WIN_LEN + 1):
            for j in range(self.BOARD_SIZE - self.WIN_LEN + 1):
                # main diagonal
                window = self.state[i*self.BOARD_SIZE + j:(i+self.WIN_LEN)*self.BOARD_SIZE + j + self.WIN_LEN:self.BOARD_SIZE + 1]
                if sum(window == player) == 4 and sum(window == 0) == 1:
                    count += 1
                # anti-diagonal
                window = self.state[(i+self.WIN_LEN-1)*self.BOARD_SIZE + j:(i-1)*self.BOARD_SIZE + j + self.WIN_LEN:self.BOARD_SIZE - 1]
                if sum(window == player) == 4 and sum(window == 0) == 1:
                    count += 1
        return count

    def step(self, action):
        """Execute action. Returns (state, reward, done, info)"""
        if action < 0 or action >= self.N_ACTIONS:
            raise ValueError(f"Action {action} out of range [0, {self.N_ACTIONS-1}]")
        if self.state[action] != 0:
            raise ValueError(f"Action {action} already occupied")
        
        player = self.current_player
        self.state[action] = player
        self.last_action = action
        
        # Check win
        if self._is_winning_move(action, player):
            return self.state.copy(), 1.0, True, {"winner": int(player)}
        
        # Check draw
        if len(self.get_valid_actions()) == 0:
            return self.state.copy(), 0.0, True, {"winner": 0}
        
        # Continue game
        self.current_player *= -1            
        return self.state.copy(), 0.0, False, {"winner": None}
    


if __name__ == "__main__":
    x = Qango()
    print(x.state)
    valid_moves = x.get_valid_actions()
    print(valid_moves)
    print("Testing step function with action 0")
    state, reward, done, info = x.step(0)
    print(f"State: {state}")
    print(f"Reward: {reward}")
    print(f"Done: {done}")
    print(f"Info: {info}")

