import { useState, type FormEvent, type ReactNode } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { api } from '../../api/client';
import { AuthContext } from './authContext';

function Screen({ children }: { children: ReactNode }) {
  return (
    <div className="auth-screen">
      <div className="auth-card">{children}</div>
    </div>
  );
}

/**
 * The app shell is public; the API is not. When APP_PASSWORD is set the shell
 * loads, asks /api/session, and shows this form until the signed cookie is
 * issued. With no password configured the gate renders the app directly.
 */
export function AuthGate({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [inviteCode, setInviteCode] = useState('');
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const session = useQuery({
    queryKey: ['session'],
    queryFn: api.session,
    retry: false,
    refetchOnWindowFocus: true,
  });

  const logout = async () => {
    try {
      await api.logout();
    } finally {
      await queryClient.invalidateQueries({ queryKey: ['session'] });
    }
  };

  if (session.isPending) {
    return (
      <Screen>
        <h1>Qgent</h1>
        <p>正在连接服务…</p>
      </Screen>
    );
  }

  if (session.isError) {
    return (
      <Screen>
        <h1>Qgent</h1>
        <p>{session.error instanceof Error ? session.error.message : '无法连接服务'}</p>
      </Screen>
    );
  }

  const info = session.data;

  if (info.required && !info.authenticated) {
    const userMode = info.mode === 'user';
    const canRegister = userMode && Boolean(info.registration);
    const registering = canRegister && mode === 'register';
    const canSubmit = registering
      ? Boolean(
          email.trim() &&
            password.length >= 8 &&
            password === confirm &&
            inviteCode.trim(),
        )
      : Boolean(password) && (!userMode || Boolean(email.trim()));

    const submit = async (event: FormEvent) => {
      event.preventDefault();
      if (!canSubmit || submitting) return;
      setSubmitting(true);
      setError('');
      try {
        if (registering) {
          await api.register(
            email.trim(),
            password,
            inviteCode.trim(),
          );
        } else {
          await api.login(
            password,
            userMode ? email.trim() : undefined,
          );
        }
        setPassword('');
        setConfirm('');
        setInviteCode('');
        await queryClient.invalidateQueries({ queryKey: ['session'] });
      } catch (loginError) {
        setError(
          loginError instanceof Error
            ? loginError.message
            : registering
              ? '注册失败'
              : '登录失败',
        );
      } finally {
        setSubmitting(false);
      }
    };

    return (
      <Screen>
        <h1>Qgent</h1>
        <p>
          {registering
            ? '填写邀请码创建独立账号；文献库、对话和用量都与其他用户隔离。'
            : userMode
              ? '使用邮箱和密码登录。首次部署的引导账号是 owner@local。'
              : '输入访问密码后继续。Cookie 只会保存在当前浏览器。'}
        </p>
        <form onSubmit={submit}>
          {userMode ? (
            <input
              type="email"
              value={email}
              autoFocus
              autoComplete="username"
              placeholder="邮箱"
              aria-label="邮箱"
              onChange={(event) => setEmail(event.target.value)}
            />
          ) : null}
          <input
            type="password"
            value={password}
            autoFocus={!userMode}
            autoComplete={
              registering ? 'new-password' : 'current-password'
            }
            minLength={registering ? 8 : undefined}
            placeholder={registering ? '密码（至少 8 位）' : '密码'}
            aria-label="密码"
            onChange={(event) => setPassword(event.target.value)}
          />
          {registering ? (
            <>
              <input
                type="password"
                value={confirm}
                autoComplete="new-password"
                minLength={8}
                placeholder="确认密码"
                aria-label="确认密码"
                onChange={(event) => setConfirm(event.target.value)}
              />
              <input
                value={inviteCode}
                autoComplete="off"
                placeholder="邀请码"
                aria-label="邀请码"
                onChange={(event) => setInviteCode(event.target.value)}
              />
            </>
          ) : null}
          {error ? <div className="auth-error">{error}</div> : null}
          <button type="submit" disabled={submitting || !canSubmit}>
            {submitting
              ? registering
                ? '注册中…'
                : '登录中…'
              : registering
                ? '注册并进入'
                : '进入工作台'}
          </button>
        </form>
        {canRegister ? (
          <button
            type="button"
            className="auth-switch"
            onClick={() => {
              setMode(registering ? 'login' : 'register');
              setError('');
            }}
          >
            {registering ? '已有账号？返回登录' : '没有账号？用邀请码注册'}
          </button>
        ) : null}
      </Screen>
    );
  }

  return (
    <AuthContext.Provider
      value={{
        required: info.required,
        user: info.user ?? null,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}
