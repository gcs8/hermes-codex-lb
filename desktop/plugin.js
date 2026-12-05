/**
 * codex-lb plugin: desktop half.
 *
 * A "Codex-LB" page (sidebar nav) and a status-bar chip. Data comes from this plugin's own
 * backend (dashboard/plugin_api.py) through ctx.rest, so the codex-lb API key never reaches
 * the renderer. SDK components and theme variables only.
 */

import {
  Badge, Button, ConfirmDialog, EmptyState, host, relativeTime, ROUTES_AREA, SIDEBAR_NAV_AREA,
  STATUSBAR_AREAS, StatusDot, Tip, useMutation, useQuery, useQueryClient
} from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'codex-lb'
const PATH = '/codex-lb'
const POLL_MS = 60000
const UNCONFIGURED_POLL_MS = 300000
const STALE_MS = 30000
const LITERAL_PREFIX = 'literal:'

let rest = null

const isFiniteNum = value => typeof value === 'number' && Number.isFinite(value)
const pct = value => (isFiniteNum(value) ? `${Math.round(value)}%` : '–')
const num = value => (isFiniteNum(value) ? value.toLocaleString() : '–')
const usd = value => (isFiniteNum(value) ? `$${value.toFixed(2)}` : '–')

function toneForRemaining(value) {
  if (!isFiniteNum(value)) return 'muted'
  if (value < 10) return 'bad'
  if (value < 30) return 'warn'
  return 'good'
}

function worstRemaining(pool) {
  const values = [pool?.primary, pool?.secondary].filter(isFiniteNum)
  return values.length > 0 ? Math.min(...values) : null
}

function errorText(err) {
  const message = String(err?.message || err || 'Unknown error')
  const match = /^(\d{3}):\s*(\{[\s\S]*)$/.exec(message)
  if (match) {
    const [, code, body] = match
    try {
      const { detail } = JSON.parse(body)
      if (typeof detail === 'string') return `${code} — ${detail}`
    } catch {
      // Keep the original message if the response body isn't valid JSON.
    }
  }
  return message
}

function parseExpiryMs(value) {
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value < 0) return null
    return value < 1e11 ? value * 1000 : value
  }
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return null
    if (/^(?:0(?:\.0+)?|\d{9,}(?:\.\d+)?)$/.test(trimmed)) {
      const numeric = Number(trimmed)
      if (!Number.isFinite(numeric) || numeric < 0) return null
      return numeric < 1e11 ? numeric * 1000 : numeric
    }
    const parsed = Date.parse(trimmed)
    return Number.isFinite(parsed) ? parsed : null
  }
  return null
}

function creditIds(credit) {
  const accountId = typeof credit?.account_id === 'string' ? credit.account_id.trim() : ''
  const redeemId = typeof credit?.redeem_id === 'string' ? credit.redeem_id.trim() : ''
  return { accountId, redeemId, hasIds: Boolean(accountId && redeemId) }
}

function sameCredit(a, b) {
  if (!a || !b) return false
  const idsA = creditIds(a)
  const idsB = creditIds(b)
  return idsA.hasIds && idsB.hasIds && idsA.accountId === idsB.accountId && idsA.redeemId === idsB.redeemId
}

function findMatchingCredit(list, target) {
  if (!creditIds(target).hasIds) return null
  return list.find(item => sameCredit(item, target)) || null
}

function isCreditExpired(credit, nowMs = Date.now()) {
  if (!credit) return false
  const ms = parseExpiryMs(credit.expires_at)
  return ms !== null && ms <= nowMs
}

function describeExpiry(value, nowMs = Date.now()) {
  const hasValue = value !== null && value !== undefined && String(value).trim() !== ''
  const ms = parseExpiryMs(value)
  if (ms === null) {
    return { ms: null, expired: false, label: hasValue ? 'expiry unknown' : null, detail: null }
  }
  const expired = ms <= nowMs
  const rel = relativeTime(ms, nowMs)
  const label = expired ? `expired ${rel}` : `expires ${rel}`
  return { ms, expired, label, detail: `${label} · ${new Date(ms).toLocaleString()}` }
}

function redeemDescription(credit, nowMs = Date.now()) {
  if (!credit) return ''
  const account = credit.account || 'this account'
  const expiry = describeExpiry(credit.expires_at, nowMs)
  const expiryClause = expiry.detail ? ` (${expiry.detail})` : ' (expiry unknown)'
  return `This spends the banked reset for ${account}${expiryClause} now and resets its usage window. It can't be undone.`
}

function isNotFoundError(error) {
  if (!error) return false
  const status = error.status ?? error.statusCode ?? error.response?.status
  if (status === 404) return true
  const message = error instanceof Error ? error.message : String(error)
  return (
    /no such api endpoint/i.test(message) ||
    /endpoint is likely missing/i.test(message) ||
    /(?:^\s*|error:\s*)404\b/i.test(message)
  )
}

function isConfiguredStatus(status) {
  return Boolean(status?.data?.configured) && !isNotFoundError(status?.error)
}

function statusRefetchInterval(query) {
  if (isNotFoundError(query?.state?.error)) return false
  if (query?.state?.data?.configured === false) return UNCONFIGURED_POLL_MS
  return POLL_MS
}

function pollRefetchInterval(query) {
  return isNotFoundError(query?.state?.error) ? false : POLL_MS
}

function retryUnlessNotFound(failureCount, error) {
  return !isNotFoundError(error) && failureCount < 1
}

function useStatus() {
  return useQuery({
    queryKey: [ID, 'status'],
    queryFn: () => rest('/status'),
    refetchInterval: statusRefetchInterval,
    staleTime: STALE_MS,
    retry: retryUnlessNotFound
  })
}

function useUsage(enabled = true) {
  return useQuery({
    queryKey: [ID, 'usage'],
    queryFn: () => rest('/usage'),
    enabled,
    refetchInterval: pollRefetchInterval,
    staleTime: STALE_MS,
    retry: retryUnlessNotFound
  })
}

function Section({ title, children }) {
  return jsxs('section', {
    className: 'flex flex-col gap-2 rounded-md border border-(--ui-stroke-secondary) p-3',
    children: [jsx('h3', { className: 'text-xs font-medium text-(--ui-text-secondary)', children: title }), children]
  })
}

function Row({ label, value, tone, dotSlot = false }) {
  const dot = tone
    ? jsx(StatusDot, { tone, className: 'shrink-0' })
    : dotSlot ? jsx('span', { className: 'size-1.5 shrink-0', 'aria-hidden': true }) : null
  return jsxs('div', {
    className: 'flex items-center justify-between gap-4 text-sm',
    children: [
      jsxs('span', {
        className: 'flex items-center gap-2 text-(--ui-text-tertiary)',
        children: [dot, label]
      }),
      jsx('span', { className: 'tabular-nums', children: value })
    ]
  })
}

// Weekly-only pools (Pro, Pro Lite) report no 5-hour window: codex-lb sends
// primary: null and hides its own 5 h donut (gcs8/hermes-codex-lb#10).
const hasPrimary = usage => isFiniteNum(usage?.pool_remaining_percent?.primary)

function PoolSection({ usage, loading = false }) {
  const pool = usage?.pool_remaining_percent || {}
  return jsx(Section, {
    title: 'Pool remaining',
    children: jsxs('div', {
      className: 'flex flex-col gap-1.5',
      children: [
        loading
          ? jsx('p', { className: 'text-xs text-(--ui-text-tertiary)', 'aria-live': 'polite', children: 'Loading…' })
          : null,
        usage && !hasPrimary(usage)
          ? jsx('p', { className: 'text-xs text-(--ui-text-tertiary)', children: 'No 5-hour window in this pool.' })
          : jsx(Row, { label: '5-hour window', value: pct(pool.primary), tone: toneForRemaining(pool.primary) }),
        jsx(Row, { label: 'Weekly window', value: pct(pool.secondary), tone: toneForRemaining(pool.secondary) })
      ]
    })
  })
}

function TotalsSection({ usage, loading = false }) {
  // cached_input_tokens over all tokens (input and output): a rough share, not the
  // cache hit ratio codex-lb reports (cached over input), which needs /v1/lb/summary.
  const cached = isFiniteNum(usage?.total_tokens) && usage.total_tokens > 0 && isFiniteNum(usage?.cached_input_tokens)
    ? (usage.cached_input_tokens / usage.total_tokens) * 100
    : null
  return jsx(Section, {
    title: 'Totals (this API key)',
    children: jsxs('div', {
      className: 'flex flex-col gap-1.5',
      children: [
        loading
          ? jsx('p', { className: 'text-xs text-(--ui-text-tertiary)', 'aria-live': 'polite', children: 'Loading…' })
          : null,
        jsx(Row, { label: 'Requests', value: num(usage?.requests) }),
        jsx(Row, { label: 'Tokens', value: num(usage?.total_tokens) }),
        jsx(Row, { label: 'Cached input / all tokens', value: pct(cached) }),
        jsx(Row, { label: 'Estimated API-price cost', value: usd(usage?.cost_usd) })
      ]
    })
  })
}

function tierLabel(tier) {
  if (tier === 'unknown') return 'none'
  if (typeof tier === 'string' && tier.startsWith(LITERAL_PREFIX)) return tier.slice(LITERAL_PREFIX.length)
  return String(tier)
}

function TierSection({ tiers }) {
  if (!tiers) return null
  const last = tiers.last
  const hasOther = isFiniteNum(tiers.priority_reported_other) && tiers.priority_reported_other > 0
  const hasUnreported = isFiniteNum(tiers.priority_unreported) && tiers.priority_unreported > 0
  return jsx(Section, {
    title: 'Fast tier (requested vs reported)',
    children: jsxs('div', {
      className: 'flex flex-col gap-1.5',
      children: [
        jsx(Row, { label: 'Priority requested', value: num(tiers.priority_requested), dotSlot: true }),
        jsx(Row, {
          label: 'Reported priority',
          value: num(tiers.priority_reported),
          tone: isFiniteNum(tiers.priority_reported) && tiers.priority_reported > 0 ? 'good' : 'muted'
        }),
        hasOther || hasUnreported
          ? jsx('p', {
              className: 'text-xs text-(--ui-text-tertiary)',
              children: `${num(tiers.priority_reported_other)} reported another tier, ${num(tiers.priority_unreported)} reported none. The ChatGPT subscription backend reports default even when fast is applied, so this doesn't show whether fast ran.`
            })
          : null,
        last
          ? jsx(Row, {
              label: 'Last request',
              value: `asked ${last.requested}, reported ${tierLabel(last.served)}`,
              dotSlot: true
            })
          : null
      ]
    })
  })
}

function CreditsSection({ canRedeem, enabled = true }) {
  const client = useQueryClient()
  const credits = useQuery({
    queryKey: [ID, 'credits'],
    queryFn: () => rest('/reset-credits'),
    enabled,
    refetchInterval: pollRefetchInterval,
    staleTime: STALE_MS,
    retry: retryUnlessNotFound
  })
  const [pending, setPending] = useState(null)
  const redeem = useMutation({
    mutationFn: credit => rest('/reset-credits/redeem', {
      method: 'POST', body: { account_id: credit.account_id, redeem_id: credit.redeem_id }
    }),
    onSuccess: result => {
      const account = result?.account || 'account'
      host.notify({ kind: 'success', message: `Reset credit redeemed for ${account}` })
      if (result?.audit_warning) {
        host.notify({ kind: 'warning', title: 'Audit log warning', message: String(result.audit_warning) })
      }
    },
    onError: err => {
      host.notify({ kind: 'error', title: 'Redeem failed', message: errorText(err) })
    },
    onSettled: () => {
      client.invalidateQueries({ queryKey: [ID] })
    }
  })
  const isPendingRef = useRef(false)
  const inFlightRef = useRef(false)
  isPendingRef.current = Boolean(redeem.isPending)
  const isRedeemBusy = () => isPendingRef.current || inFlightRef.current

  const allowRedeem = Boolean(enabled) && Boolean(canRedeem) && credits.data?.can_redeem !== false
  const list = Array.isArray(credits.data?.credits)
    ? credits.data.credits.filter(item => item && typeof item === 'object')
    : []
  const nowMs = Date.now()
  const matchedPending = pending ? findMatchingCredit(list, pending) : null
  const pendingValid = Boolean(
    pending &&
    allowRedeem &&
    matchedPending &&
    !isCreditExpired(matchedPending, nowMs)
  )
  const activePending = redeem.isPending ? pending : (pendingValid ? matchedPending : null)
  const dialogCredit = activePending

  useEffect(() => {
    if (pending && !redeem.isPending && !pendingValid) {
      setPending(null)
    }
  }, [pending, redeem.isPending, pendingValid])

  return jsxs(Section, {
    title: 'Banked reset credits',
    children: [
      credits.isError
        ? jsx('p', {
            role: 'alert',
            className: 'text-xs text-destructive',
            children: errorText(credits.error)
          }, 'credits-error')
        : null,
      !credits.isError && list.length === 0
        ? jsx('p', {
            className: 'text-xs text-(--ui-text-tertiary)',
            children: credits.isLoading ? 'Loading…' : 'None available.'
          }, 'credits-empty')
        : null,
      list.length > 0
        ? jsx('div', {
            className: 'flex flex-col gap-1.5',
            children: list.map((credit, index) => {
              const { accountId, redeemId, hasIds } = creditIds(credit)
              const rowKey = hasIds ? `${accountId}:${redeemId}` : `credit-${index}`
              const accountLabel = credit.account || 'account'
              const expiry = describeExpiry(credit.expires_at, nowMs)
              const disabled = Boolean(redeem.isPending) || !hasIds || expiry.expired
              return jsxs('div', {
                className: 'flex items-center justify-between gap-3 text-sm',
                children: [
                  jsxs('span', {
                    className: 'flex flex-col',
                    children: [
                      jsx('span', { children: accountLabel }),
                      expiry.label
                        ? jsx('span', { className: 'text-xs text-(--ui-text-tertiary)', children: expiry.label })
                        : null
                    ]
                  }),
                  allowRedeem
                    ? jsx(Button, {
                        size: 'sm',
                        variant: 'outline',
                        disabled,
                        'aria-label': `Redeem reset credit for ${accountLabel}`,
                        onClick: () => {
                          if (!disabled && !isRedeemBusy() && allowRedeem && !isCreditExpired(credit, Date.now())) {
                            setPending(credit)
                          }
                        },
                        children: 'Redeem'
                      })
                    : jsx(Tip, {
                        label: enabled
                          ? 'Set mode: read_write in plugin settings to redeem'
                          : 'Backend status is unavailable; redeeming is disabled',
                        children: jsx(Badge, { variant: 'muted', children: enabled ? 'read-only' : 'unavailable' })
                      })
                ]
              }, rowKey)
            })
          }, 'credits-list')
        : null,
      jsx(ConfirmDialog, {
        open: Boolean(dialogCredit),
        onClose: () => {
          if (isRedeemBusy()) return
          setPending(cur => (cur && dialogCredit && sameCredit(cur, dialogCredit) ? null : cur))
        },
        destructive: true,
        title: 'Redeem reset credit?',
        description: redeemDescription(dialogCredit, nowMs),
        confirmLabel: 'Redeem',
        busyLabel: 'Redeeming…',
        onConfirm: async () => {
          if (isRedeemBusy()) return
          const current = dialogCredit ? findMatchingCredit(list, dialogCredit) : null
          if (!allowRedeem || !current || isCreditExpired(current, Date.now())) {
            setPending(cur => (cur && dialogCredit && sameCredit(cur, dialogCredit) ? null : cur))
            return
          }
          inFlightRef.current = true
          try {
            await redeem.mutateAsync(current)
          } finally {
            inFlightRef.current = false
          }
        }
      }, 'redeem-confirm')
    ]
  })
}

function PageLayout({ children }) {
  return jsx('div', {
    className: 'h-full overflow-auto p-4',
    children: jsx('div', {
      className: 'mx-auto flex flex-col gap-3',
      style: { maxWidth: '64rem', width: '100%' },
      children
    })
  })
}

function CodexLbPage() {
  const client = useQueryClient()
  const status = useStatus()
  const configured = isConfiguredStatus(status)
  const usage = useUsage(configured)
  const [refreshing, setRefreshing] = useState(false)
  const isRefreshing = refreshing || Boolean(status.isFetching) || Boolean(usage.isFetching)

  async function handleRefresh() {
    if (isRefreshing) return
    setRefreshing(true)
    try {
      await client.invalidateQueries({ queryKey: [ID] })
    } finally {
      setRefreshing(false)
    }
  }

  if (status.isLoading && !status.data) {
    return jsx(PageLayout, {
      children: jsx('p', { className: 'text-sm text-(--ui-text-tertiary)', children: 'Loading…' })
    })
  }

  const readWrite = status.data?.mode === 'read_write'
  const mode = readWrite ? 'read/write' : 'read-only'
  const modeBadge = configured ? `${mode}${status.isError ? ' · stale' : ''}` : 'unavailable'
  const header = jsxs('header', {
    className: 'flex items-center justify-between',
    children: [
      jsx('h2', { className: 'text-base font-semibold', children: 'Codex-LB' }),
      jsxs('div', {
        className: 'flex items-center gap-2',
        children: [
          jsx(Badge, { variant: 'outline', children: modeBadge }),
          jsx(Button, {
            size: 'sm',
            variant: 'ghost',
            disabled: isRefreshing,
            'aria-busy': isRefreshing,
            onClick: handleRefresh,
            children: isRefreshing ? 'Refreshing…' : 'Refresh'
          })
        ]
      })
    ]
  })

  if (status.isError && !status.data) {
    return jsxs(PageLayout, {
      children: [
        header,
        jsx('div', {
          role: 'alert',
          className: 'p-2',
          children: jsx(EmptyState, {
            title: 'codex-lb plugin backend unavailable',
            description: errorText(status.error)
          })
        })
      ]
    })
  }

  if (!status.data?.configured) {
    return jsxs(PageLayout, {
      children: [
        status.isError
          ? jsx('p', {
              role: 'alert',
              className: 'rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive',
              children: `Status refresh failed: ${errorText(status.error)}`
            })
          : null,
        jsx(EmptyState, {
          title: 'codex-lb is not set up',
          description: 'Add your codex-lb base URL and an API key in Settings → Plugins → codex-lb.'
        })
      ]
    })
  }

  return jsxs(PageLayout, {
    children: [
      header,
      status.isError
        ? jsx('p', {
            role: 'alert',
            className: 'rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive',
            children: `Status refresh failed (showing last known state): ${errorText(status.error)}`
          })
        : null,
      usage.isError
        ? jsx('p', {
            role: 'alert',
            className: 'rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive',
            children: usage.data
              ? `Usage refresh failed (showing last known data): ${errorText(usage.error)}`
              : errorText(usage.error)
          })
        : null,
      jsxs('div', {
        className: 'grid gap-3',
        style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(22rem, 1fr))', gap: '0.75rem' },
        children: [
          jsx(PoolSection, { usage: usage.data, loading: Boolean(usage.isLoading) }),
          jsx(TierSection, { tiers: status.data.tiers }),
          jsx(TotalsSection, { usage: usage.data, loading: Boolean(usage.isLoading) }),
          jsx(CreditsSection, { canRedeem: readWrite, enabled: configured })
        ]
      }),
      jsx('p', {
        className: 'text-xs text-(--ui-text-tertiary)',
        children: 'Use /lbfast on|off|auto in a chat to pick the fast tier for that session.'
      })
    ]
  })
}

function CodexLbChip() {
  const status = useStatus()
  const configured = isConfiguredStatus(status)
  const usage = useUsage(configured)
  if (status.isError && !status.data?.configured && !isNotFoundError(status.error)) {
    const err = errorText(status.error)
    return jsx(Tip, {
      label: `codex-lb status error: ${err}`,
      children: jsxs('button', {
        type: 'button',
        'aria-label': `Codex-LB status error: ${err}`,
        className: 'inline-flex h-full items-center gap-1.5 px-1.5 text-[0.6875rem] text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground',
        onClick: () => host.navigate(PATH),
        children: [jsx(StatusDot, { tone: 'bad' }), 'codex-lb · error']
      })
    })
  }
  if (!configured) return null
  const pool = usage.data?.pool_remaining_percent
  const primary = pool?.primary
  const secondary = pool?.secondary
  const tiers = status.data.tiers || {}
  const hasError = Boolean(status.isError || usage.isError)
  const err = status.isError ? errorText(status.error) : usage.isError ? errorText(usage.error) : null
  const worst = worstRemaining(pool)
  const hasCachedPool = worst !== null
  const baseTone = toneForRemaining(worst)
  const tone = hasError
    ? (status.isError || !hasCachedPool || baseTone === 'bad' ? 'bad' : 'warn')
    : baseTone
  // Weekly-only pools have no 5 h figure: show the weekly one and colour the dot by it.
  const weeklyOnly = Boolean(usage.data && !hasPrimary(usage.data))
  const baseLabel = weeklyOnly ? `wk ${pct(secondary)}` : `5h ${pct(primary)} · wk ${pct(secondary)}`
  const label = hasError
    ? (hasCachedPool ? `${baseLabel} · stale` : `${baseLabel} · error`)
    : baseLabel
  const tipBase = isFiniteNum(tiers.priority_requested) && tiers.priority_requested > 0
    ? `codex-lb pool remaining · fast requested ${tiers.priority_requested}x`
    : 'codex-lb pool remaining'
  const tipLabel = hasError
    ? (hasCachedPool ? `${tipBase} · stale (${err})` : `codex-lb error: ${err}`)
    : (usage.isLoading && !usage.data ? `${tipBase} · loading…` : tipBase)
  const ariaSummary = weeklyOnly
    ? `weekly ${pct(secondary)}`
    : `5-hour ${pct(primary)}, weekly ${pct(secondary)}`
  const ariaLabel = hasError
    ? `Codex-LB pool remaining (${hasCachedPool ? 'stale' : 'error'}: ${err}): ${ariaSummary}`
    : `Codex-LB pool remaining: ${ariaSummary}`
  return jsx(Tip, {
    label: tipLabel,
    children: jsxs('button', {
      type: 'button',
      'aria-label': ariaLabel,
      className: 'inline-flex h-full items-center gap-1.5 px-1.5 text-[0.6875rem] text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground',
      onClick: () => host.navigate(PATH),
      children: [jsx(StatusDot, { tone }), label]
    })
  })
}

export default {
  id: ID,
  name: 'Codex-LB',
  register(ctx) {
    rest = ctx.rest
    ctx.registerMany([
      { id: 'page', area: ROUTES_AREA, data: { path: PATH }, render: () => jsx(CodexLbPage, {}) },
      { id: 'nav', area: SIDEBAR_NAV_AREA, data: { path: PATH, label: 'Codex-LB', codicon: 'pulse' } },
      { id: 'chip', area: STATUSBAR_AREAS.right, order: 150, render: () => jsx(CodexLbChip, {}) }
    ])
  }
}
