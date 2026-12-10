import { createContext, useContext } from 'react';
import type { SessionUser } from '../../api/types';

export interface AuthState {
  required: boolean;
  user: SessionUser | null;
  logout: () => Promise<void>;
}

export const AuthContext = createContext<AuthState>({
  required: false,
  user: null,
  logout: async () => {},
});

export function useAuth(): AuthState {
  return useContext(AuthContext);
}
