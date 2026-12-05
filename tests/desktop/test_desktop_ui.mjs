import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import vm from 'node:vm'

const PLUGIN_SOURCE = readFileSync(new URL('../../desktop/plugin.js', import.meta.url), 'utf8')

const Badge = Symbol('Badge')
const Button = Symbol('Button')
const ConfirmDialog = Symbol('ConfirmDialog')
const EmptyState = Symbol('EmptyState')
const StatusDot = Symbol('StatusDot')
const Tip = Symbol('Tip')

const ROUTES_AREA = 'routes'
const SIDEBAR_NAV_AREA = 'sidebarNav'
const STATUSBAR_AREAS = { left: 'statusBar.left', right: 'statusBar.right' }

function createHarness() {
  const notifications = []
  const navigations = []
  const invalidations = []
  const restCalls = []
  const queryMap = new Map()
  const queryOptsMap = new Map()
  const stateMap = new Map()
  const refMap = new Map()
  const effectDepsMap = new Map()
  const effectCleanupsMap = new Map()

  let restImpl = async () => ({})
  let invalidateImpl = async () => {}
  let mutationPendingOverride = null
  let lastMutationOpts = null
  let currentComponentPath = ''
  let hookCursor = 0
  let stateVersion = 0
  let pendingEffects = []

  function setQuery(key, value) {
    queryMap.set(key.join(':'), value)
  }

  function resetState() {
    stateMap.clear()
    refMap.clear()
    effectDepsMap.clear()
    effectCleanupsMap.clear()
  }

  function formatRelative(targetMs, nowMs = Date.now()) {
    if (typeof targetMs !== 'number' || !Number.isFinite(targetMs)) {
      throw new RangeError('Value need to be finite number for relativeTime')
    }
    const diffSec = Math.round((targetMs - nowMs) / 1000)
    if (Math.abs(diffSec) < 60) {
      return diffSec === 0 ? 'now' : diffSec > 0 ? `in ${diffSec} sec` : `${Math.abs(diffSec)} sec ago`
    }
    const diffMin = Math.round(diffSec / 60)
    if (Math.abs(diffMin) < 60) {
      return diffMin > 0 ? `in ${diffMin} min` : `${Math.abs(diffMin)} min ago`
    }
    const diffHr = Math.round(diffMin / 60)
    return diffHr > 0 ? `in ${diffHr} hr.` : `${Math.abs(diffHr)} hr. ago`
  }

  const host = {
    notify(payload) {
      notifications.push(payload)
    },
    navigate(path) {
      navigations.push(path)
    }
  }

  const queryClient = {
    invalidateQueries(arg) {
      invalidations.push(arg)
      return invalidateImpl(arg)
    }
  }

  function useState(initial) {
    const slotKey = `${currentComponentPath}#${hookCursor++}`
    if (!stateMap.has(slotKey)) {
      stateMap.set(slotKey, typeof initial === 'function' ? initial() : initial)
    }
    const setValue = next => {
      const prev = stateMap.get(slotKey)
      const resolved = typeof next === 'function' ? next(prev) : next
      if (!Object.is(prev, resolved)) {
        stateMap.set(slotKey, resolved)
        stateVersion += 1
      }
    }
    return [stateMap.get(slotKey), setValue]
  }

  function useEffect(fn, deps) {
    const slotKey = `${currentComponentPath}#eff#${hookCursor++}`
    pendingEffects.push({ slotKey, fn, deps })
  }

  function useRef(initial) {
    const slotKey = `${currentComponentPath}#ref#${hookCursor++}`
    if (!refMap.has(slotKey)) {
      refMap.set(slotKey, { current: initial })
    }
    return refMap.get(slotKey)
  }

  function depsChanged(prev, next) {
    if (next === undefined) return true
    if (prev === undefined || prev.length !== next.length) return true
    for (let i = 0; i < next.length; i += 1) {
      if (!Object.is(prev[i], next[i])) return true
    }
    return false
  }

  function useQuery(opts) {
    const key = opts.queryKey.join(':')
    queryOptsMap.set(key, opts)
    const found = queryMap.get(key)
    if (found) return found
    return {
      data: undefined,
      error: null,
      isError: false,
      isFetching: false,
      isLoading: false,
      refetch: async () => ({})
    }
  }

  function useMutation(opts) {
    lastMutationOpts = opts
    const slotKey = `${currentComponentPath}#mut#${hookCursor++}`
    if (!stateMap.has(slotKey)) {
      stateMap.set(slotKey, false)
    }
    const isPending = mutationPendingOverride !== null ? mutationPendingOverride : Boolean(stateMap.get(slotKey))
    return {
      isPending,
      async mutateAsync(variables) {
        stateMap.set(slotKey, true)
        let data
        let error = null
        try {
          data = await opts.mutationFn(variables)
          stateMap.set(slotKey, false)
          if (opts.onSuccess) opts.onSuccess(data, variables)
          return data
        } catch (err) {
          error = err
          stateMap.set(slotKey, false)
          if (opts.onError) opts.onError(err, variables)
          throw err
        } finally {
          if (opts.onSettled) opts.onSettled(data, error, variables)
        }
      }
    }
  }

  function makeElement(type, props, key) {
    return { $$el: true, type, props: props || {}, key: key ?? null }
  }

  async function loadPlugin() {
    const sdkModule = new vm.SyntheticModule(
      [
        'Badge', 'Button', 'ConfirmDialog', 'EmptyState', 'host', 'relativeTime',
        'ROUTES_AREA', 'SIDEBAR_NAV_AREA', 'STATUSBAR_AREAS', 'StatusDot', 'Tip',
        'useMutation', 'useQuery', 'useQueryClient'
      ],
      function initSdk() {
        this.setExport('Badge', Badge)
        this.setExport('Button', Button)
        this.setExport('ConfirmDialog', ConfirmDialog)
        this.setExport('EmptyState', EmptyState)
        this.setExport('host', host)
        this.setExport('relativeTime', formatRelative)
        this.setExport('ROUTES_AREA', ROUTES_AREA)
        this.setExport('SIDEBAR_NAV_AREA', SIDEBAR_NAV_AREA)
        this.setExport('STATUSBAR_AREAS', STATUSBAR_AREAS)
        this.setExport('StatusDot', StatusDot)
        this.setExport('Tip', Tip)
        this.setExport('useMutation', useMutation)
        this.setExport('useQuery', useQuery)
        this.setExport('useQueryClient', () => queryClient)
      }
    )

    const reactModule = new vm.SyntheticModule(
      ['useEffect', 'useRef', 'useState'],
      function initReact() {
        this.setExport('useEffect', useEffect)
        this.setExport('useRef', useRef)
        this.setExport('useState', useState)
      }
    )

    const jsxModule = new vm.SyntheticModule(
      ['jsx', 'jsxs'],
      function initJsx() {
        this.setExport('jsx', makeElement)
        this.setExport('jsxs', makeElement)
      }
    )

    const pluginModule = new vm.SourceTextModule(PLUGIN_SOURCE, {
      identifier: 'desktop/plugin.js'
    })

    await pluginModule.link(async specifier => {
      if (specifier === '@hermes/plugin-sdk') return sdkModule
      if (specifier === 'react') return reactModule
      if (specifier === 'react/jsx-runtime') return jsxModule
      throw new Error(`Unexpected import specifier: ${specifier}`)
    })
    await pluginModule.evaluate()

    const contributions = []
    const plugin = pluginModule.namespace.default
    plugin.register({
      rest(path, opts) {
        restCalls.push({ path, opts })
        return restImpl(path, opts)
      },
      registerMany(items) {
        contributions.push(...items)
      }
    })

    const pageContribution = contributions.find(c => c.id === 'page')
    const chipContribution = contributions.find(c => c.id === 'chip')
    assert.ok(pageContribution, 'page contribution must be registered')
    assert.ok(chipContribution, 'chip contribution must be registered')

    function expand(node, path = 'root') {
      if (node === null || node === undefined || typeof node !== 'object') return node
      if (Array.isArray(node)) {
        return node.map((child, idx) => expand(child, `${path}[${idx}]`))
      }
      if (!node.$$el) return node
      if (typeof node.type === 'function') {
        const compPath = `${path}/${node.type.name || 'anon'}:${node.key ?? ''}`
        const prevPath = currentComponentPath
        const prevCursor = hookCursor
        currentComponentPath = compPath
        hookCursor = 0
        let rendered
        try {
          rendered = node.type(node.props)
        } finally {
          currentComponentPath = prevPath
          hookCursor = prevCursor
        }
        return expand(rendered, compPath)
      }
      const nextProps = { ...node.props }
      if ('children' in nextProps) {
        nextProps.children = expand(nextProps.children, `${path}/${String(node.type)}:${node.key ?? ''}`)
      }
      return { ...node, props: nextProps }
    }

    function renderRoot(renderFn, rootPath) {
      const rootPrefix = `${rootPath}/`
      for (let pass = 0; pass < 10; pass += 1) {
        pendingEffects = []
        const versionBefore = stateVersion
        const tree = expand(renderFn(), rootPath)
        const activeSlots = new Set(pendingEffects.map(effect => effect.slotKey))

        for (const slotKey of [...effectDepsMap.keys()]) {
          if (slotKey.startsWith(rootPrefix) && !activeSlots.has(slotKey)) {
            const cleanup = effectCleanupsMap.get(slotKey)
            if (typeof cleanup === 'function') cleanup()
            effectCleanupsMap.delete(slotKey)
            effectDepsMap.delete(slotKey)
          }
        }

        for (const { slotKey, fn, deps } of pendingEffects) {
          const isMount = !effectDepsMap.has(slotKey)
          const prevDeps = effectDepsMap.get(slotKey)
          if (isMount || depsChanged(prevDeps, deps)) {
            const prevCleanup = effectCleanupsMap.get(slotKey)
            if (typeof prevCleanup === 'function') prevCleanup()
            effectDepsMap.set(slotKey, deps ? [...deps] : undefined)
            const nextCleanup = fn()
            if (typeof nextCleanup === 'function') {
              effectCleanupsMap.set(slotKey, nextCleanup)
            } else {
              effectCleanupsMap.delete(slotKey)
            }
          }
        }

        if (stateVersion === versionBefore) {
          return tree
        }
      }
      throw new Error(`Effect re-render loop exceeded 10 passes for ${rootPath}`)
    }

    return {
      renderPage: () => renderRoot(() => pageContribution.render(), 'page'),
      renderChip: () => renderRoot(() => chipContribution.render(), 'chip')
    }
  }

  return {
    notifications,
    navigations,
    invalidations,
    restCalls,
    setQuery,
    getQueryOpts: key => queryOptsMap.get(key.join(':')),
    resetState,
    setRestImpl: fn => { restImpl = fn },
    setInvalidateImpl: fn => { invalidateImpl = fn },
    setMutationPendingOverride: value => { mutationPendingOverride = value },
    getLastMutationOpts: () => lastMutationOpts,
    loadPlugin
  }
}

function findAll(node, predicate, out = []) {
  if (node === null || node === undefined) return out
  if (Array.isArray(node)) {
    for (const child of node) findAll(child, predicate, out)
    return out
  }
  if (typeof node === 'object' && node.$$el) {
    if (predicate(node)) out.push(node)
    if ('children' in node.props) findAll(node.props.children, predicate, out)
  }
  return out
}

function textContent(node) {
  if (node === null || node === undefined || typeof node === 'boolean') return ''
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(textContent).join('')
  if (typeof node === 'object' && node.$$el) return textContent(node.props.children)
  return ''
}

function findSectionByTitle(tree, title) {
  return findAll(tree, n => n.type === 'section' && textContent(n.props.children[0]) === title)[0]
}

function assertHeaderBadge(tree, expected) {
  const [header] = findAll(tree, n => n.type === 'header')
  const badges = findAll(header, n => n.type === Badge)
  assert.equal(badges.length, 1)
  assert.equal(badges[0].props.variant, 'outline')
  assert.equal(textContent(badges[0]), expected)
}

test('CodexLbPage bounds each view inside the full-height scroll container', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  for (const status of [
    { data: { configured: true, mode: 'read_only' } },
    { data: { configured: false } },
    { isError: true, error: new Error('backend unreachable') }
  ]) {
    h.setQuery(['codex-lb', 'status'], status)
    const tree = renderPage()
    assert.match(tree.props.className, /\bh-full\b/)
    assert.match(tree.props.className, /\boverflow-auto\b/)
    assert.equal(tree.props.style?.maxWidth, undefined)
    const content = tree.props.children
    assert.deepEqual({ ...content.props.style }, { maxWidth: '64rem', width: '100%' })
    if (status.data?.configured) {
      const [grid] = findAll(content, n => n.props.style?.display === 'grid')
      assert.equal(grid.props.className, 'grid gap-3')
      assert.equal(grid.props.style.gridTemplateColumns, 'repeat(auto-fit, minmax(22rem, 1fr))')
      assert.equal(grid.props.style.gap, '0.75rem')
      assert.ok(findSectionByTitle(grid, 'Pool remaining'))
      assert.ok(findSectionByTitle(grid, 'Totals (this API key)'))
      const [hint] = findAll(content, n => n.type === 'p' && textContent(n).startsWith('Use /lbfast'))
      assert.equal(hint.props.className, 'text-xs text-(--ui-text-tertiary)')
    }
  }
})

test('TierSection reserves the same dot space for each row label', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, tiers: {
    priority_requested: 2,
    priority_reported: 1,
    last: { requested: 'priority', served: 'priority' }
  } } })

  const section = findSectionByTitle(renderPage(), 'Fast tier (requested vs reported)')
  for (const label of ['Priority requested', 'Reported priority', 'Last request']) {
    const [rowLabel] = findAll(section, n => n.type === 'span' && textContent(n) === label)
    const [slot] = rowLabel.props.children
    if (label === 'Reported priority') {
      assert.equal(slot.type, StatusDot)
      assert.equal(slot.props.tone, 'good')
    } else {
      assert.equal(slot.type, 'span')
      assert.equal(slot.props['aria-hidden'], true)
      assert.equal(slot.props.className, 'size-1.5 shrink-0')
    }
  }
})

test('ConfirmDialog keeps a stable key outside the credit list across list length changes', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 80, secondary: 70 } }, isLoading: false, isError: false })

  const futureIso = new Date(Date.now() + 3600_000).toISOString()
  const creditSets = [
    [],
    [{ account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: futureIso }],
    [
      { account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: futureIso },
      { account_id: 'acc-2', redeem_id: 'red-2', account: 'bo…@example.test', expires_at: futureIso },
      { account_id: 'acc-3', redeem_id: 'red-3', account: 'ca…@example.test', expires_at: futureIso }
    ],
    []
  ]

  const positions = []
  for (const credits of creditSets) {
    h.setQuery(['codex-lb', 'credits'], { data: { credits, can_redeem: true }, isLoading: false, isError: false })
    const tree = renderPage()
    const section = findSectionByTitle(tree, 'Banked reset credits')
    assert.ok(section)
    const sectionChildren = section.props.children[1]
    assert.ok(Array.isArray(sectionChildren))
    const dialogIndex = sectionChildren.findIndex(child => child && child.type === ConfirmDialog)
    assert.notEqual(dialogIndex, -1)
    assert.equal(sectionChildren[dialogIndex].key, 'redeem-confirm')
    positions.push(dialogIndex)

    if (credits.length > 0) {
      const listContainer = sectionChildren.find(child => child && child.key === 'credits-list')
      assert.ok(listContainer, 'credit rows must be wrapped in their own keyed container')
      assert.equal(listContainer.props.children.length, credits.length)
      assert.equal(listContainer.props.children[0].key, 'acc-1:red-1')
    }
  }

  assert.deepEqual(new Set(positions), new Set([positions[0]]), 'ConfirmDialog sibling index must not shift with list length')
})

test('Numeric formatters and toneForRemaining reject null, undefined, NaN, and Infinity', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_only', tiers: null }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'credits'], { data: { credits: [], can_redeem: false }, isLoading: false, isError: false })

  // cached_input_tokens: null -> must render '–', NEVER '0%'
  h.setQuery(['codex-lb', 'usage'], {
    data: {
      requests: NaN,
      total_tokens: 1000,
      cached_input_tokens: null,
      cost_usd: Infinity,
      pool_remaining_percent: { primary: NaN, secondary: Infinity }
    },
    isLoading: false,
    isError: false
  })
  let tree = renderPage()
  let totalsText = textContent(findSectionByTitle(tree, 'Totals (this API key)'))
  assert.match(totalsText, /Requests–/)
  assert.match(totalsText, /Cached input \/ all tokens–/)
  assert.match(totalsText, /Estimated API-price cost–/)
  assert.doesNotMatch(totalsText, /NaN|Infinity|0%/)

  // Non-finite primary (NaN) is NOT treated as a finite 5-hour window; Infinity secondary -> muted
  const poolSection = findSectionByTitle(tree, 'Pool remaining')
  const poolText = textContent(poolSection)
  assert.match(poolText, /No 5-hour window in this pool\./)
  assert.match(poolText, /Weekly window–/)
  assert.doesNotMatch(poolText, /NaN|Infinity/)
  const poolDots = findAll(poolSection, n => n.type === StatusDot)
  assert.equal(poolDots.length, 1)
  assert.equal(poolDots[0].props.tone, 'muted')

  // Undefined usage (before data arrives) renders both placeholder rows with muted dots
  h.setQuery(['codex-lb', 'usage'], { data: undefined, isLoading: false, isError: false })
  tree = renderPage()
  const placeholderDots = findAll(findSectionByTitle(tree, 'Pool remaining'), n => n.type === StatusDot)
  assert.equal(placeholderDots.length, 2)
  assert.equal(placeholderDots[0].props.tone, 'muted')
  assert.equal(placeholderDots[1].props.tone, 'muted')

  // cached_input_tokens: undefined -> must render '–', NEVER 'NaN%'
  h.setQuery(['codex-lb', 'usage'], {
    data: {
      requests: 12,
      total_tokens: 1000,
      cached_input_tokens: undefined,
      cost_usd: NaN,
      pool_remaining_percent: { primary: 5, secondary: 25 }
    },
    isLoading: false,
    isError: false
  })
  tree = renderPage()
  totalsText = textContent(findSectionByTitle(tree, 'Totals (this API key)'))
  assert.match(totalsText, /Cached input \/ all tokens–/)
  assert.match(totalsText, /Estimated API-price cost–/)
  assert.doesNotMatch(totalsText, /NaN/)

  const poolDots2 = findAll(findSectionByTitle(tree, 'Pool remaining'), n => n.type === StatusDot)
  assert.equal(poolDots2[0].props.tone, 'bad')
  assert.equal(poolDots2[1].props.tone, 'warn')

  // valid 0 cached tokens renders 0% and finite cost formats with 2 decimals
  h.setQuery(['codex-lb', 'usage'], {
    data: {
      requests: 5,
      total_tokens: 1000,
      cached_input_tokens: 0,
      cost_usd: 1.5,
      pool_remaining_percent: { primary: 80, secondary: 60 }
    },
    isLoading: false,
    isError: false
  })
  tree = renderPage()
  totalsText = textContent(findSectionByTitle(tree, 'Totals (this API key)'))
  assert.match(totalsText, /Cached input \/ all tokens0%/)
  assert.match(totalsText, /Estimated API-price cost\$1\.50/)
})

test('Refresh button invalidates all codex-lb queries including credits and shows busy state', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_only', tiers: null }, isLoading: false, isError: false, isFetching: false })
  h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 80, secondary: 80 } }, isLoading: false, isError: false, isFetching: false })
  h.setQuery(['codex-lb', 'credits'], { data: { credits: [], can_redeem: false }, isLoading: false, isError: false })

  let releaseRefresh
  h.setInvalidateImpl(() => new Promise(resolve => { releaseRefresh = resolve }))

  let tree = renderPage()
  const refreshBtn = findAll(tree, n => n.type === Button && textContent(n) === 'Refresh')[0]
  assert.ok(refreshBtn)
  assert.equal(refreshBtn.props.disabled, false)

  const refreshPromise = refreshBtn.props.onClick()
  assert.equal(h.invalidations.length, 1)
  assert.deepEqual(h.invalidations[0], { queryKey: ['codex-lb'] })

  // While refreshing, button is disabled/busy and ignores duplicate clicks
  tree = renderPage()
  const busyBtn = findAll(tree, n => n.type === Button && textContent(n) === 'Refreshing…')[0]
  assert.ok(busyBtn)
  assert.equal(busyBtn.props.disabled, true)
  assert.equal(busyBtn.props['aria-busy'], true)
  await busyBtn.props.onClick()
  assert.equal(h.invalidations.length, 1)

  releaseRefresh()
  await refreshPromise

  tree = renderPage()
  const idleBtn = findAll(tree, n => n.type === Button && textContent(n) === 'Refresh')[0]
  assert.ok(idleBtn)
  assert.equal(idleBtn.props.disabled, false)
})

test('CreditsSection guards pending state, notifies on error/audit_warning, invalidates onSettled, and validates expiry/IDs', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  const now = Date.now()
  const futureIso = new Date(now + 7200_000).toISOString()
  const futureEpochSec = Math.floor((now + 10800_000) / 1000)
  const futureEpochMs = now + 14400_000
  const pastIso = new Date(now - 3600_000).toISOString()

  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 50, secondary: 50 } }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'credits'], {
    data: {
      can_redeem: true,
      credits: [
        { account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: futureIso },
        { account_id: 'acc-2', redeem_id: 'red-2', account: 'bo…@example.test', expires_at: futureEpochSec },
        { account_id: 'acc-3', redeem_id: 'red-3', account: 'ca…@example.test', expires_at: futureEpochMs },
        { account_id: 'acc-4', redeem_id: 'red-4', account: 'da…@example.test', expires_at: pastIso },
        { account_id: '', redeem_id: 'red-5', account: 'ev…@example.test', expires_at: 'not-a-date' }
      ]
    },
    isLoading: false,
    isError: false
  })

  let tree = renderPage()
  let section = findSectionByTitle(tree, 'Banked reset credits')
  const listContainer = findAll(section, n => n.key === 'credits-list')[0]
  assert.equal(listContainer.props.children[0].key, 'acc-1:red-1')
  assert.equal(listContainer.props.children[4].key, 'credit-4')

  // Check expiry formatting (no 'expires ... ago', handles numeric epochs and invalid dates)
  assert.match(textContent(listContainer.props.children[0]), /expires in 2 hr/)
  assert.match(textContent(listContainer.props.children[1]), /expires in 3 hr/)
  assert.match(textContent(listContainer.props.children[2]), /expires in 4 hr/)
  assert.match(textContent(listContainer.props.children[3]), /expired 1 hr\. ago/)
  assert.doesNotMatch(textContent(listContainer.props.children[3]), /expires .* ago/)
  assert.match(textContent(listContainer.props.children[4]), /expiry unknown/)

  // Redeem buttons have accessible aria-labels and disable expired / missing-ID rows
  const buttons = findAll(section, n => n.type === Button)
  assert.equal(buttons.length, 5)
  assert.equal(buttons[0].props['aria-label'], 'Redeem reset credit for al…@example.test')
  assert.equal(buttons[0].props.disabled, false)
  assert.equal(buttons[3].props.disabled, true, 'expired credit must disable Redeem')
  assert.equal(buttons[4].props.disabled, true, 'blank account_id must disable Redeem')

  // ConfirmDialog onConfirm with pending === null is a safe no-op
  let dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
  assert.equal(dialog.props.open, false)
  await dialog.props.onConfirm()
  assert.equal(h.restCalls.length, 0, 'onConfirm must be a no-op when pending is null')

  // Open ConfirmDialog for first credit and verify expiry + irreversibility text
  buttons[0].props.onClick()
  tree = renderPage()
  dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
  assert.equal(dialog.props.open, true)
  assert.match(dialog.props.description, /al…@example\.test/)
  assert.ok(dialog.props.description.includes(`expires in 2 hr. · ${new Date(futureIso).toLocaleString()}`))
  assert.match(dialog.props.description, /can't be undone/i)

  // While redeem.isPending is true: all Redeem buttons disabled, onClose and onConfirm blocked
  h.setMutationPendingOverride(true)
  tree = renderPage()
  section = findSectionByTitle(tree, 'Banked reset credits')
  for (const btn of findAll(section, n => n.type === Button)) {
    assert.equal(btn.props.disabled, true)
  }
  dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
  dialog.props.onClose()
  await dialog.props.onConfirm()
  assert.equal(h.restCalls.length, 0, 'onConfirm must be a no-op while isPending')
  tree = renderPage()
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true, 'onClose must not dismiss while isPending')

  // Clear override and test error path (post-upstream audit failure / 500 / 404): notifies error + invalidates onSettled
  h.setMutationPendingOverride(null)
  h.setRestImpl(async () => { throw new Error('HTTP 500: audit write failed') })
  tree = renderPage()
  dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
  await assert.rejects(() => dialog.props.onConfirm(), /audit write failed/)
  assert.equal(h.notifications.at(-1).kind, 'error')
  assert.equal(h.notifications.at(-1).title, 'Redeem failed')
  assert.match(h.notifications.at(-1).message, /audit write failed/)
  assert.deepEqual(h.invalidations.at(-1), { queryKey: ['codex-lb'] }, 'onSettled must invalidate queries after error')

  // Test success path with audit_warning: surfaces both success and warning notifications + invalidates
  const prevInvCount = h.invalidations.length
  h.setRestImpl(async () => ({ account: 'al…@example.test', audit_warning: 'local audit log unavailable' }))
  await dialog.props.onConfirm()
  assert.equal(h.invalidations.length, prevInvCount + 1)
  const lastTwo = h.notifications.slice(-2)
  assert.equal(lastTwo[0].kind, 'success')
  assert.equal(lastTwo[1].kind, 'warning')
  assert.match(lastTwo[1].message, /local audit log unavailable/)

  // If credits.data.can_redeem turns false, ConfirmDialog closes immediately
  h.setQuery(['codex-lb', 'credits'], {
    data: { can_redeem: false, credits: [{ account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: futureIso }] },
    isLoading: false,
    isError: false
  })
  tree = renderPage()
  dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
  assert.equal(dialog.props.open, false, 'ConfirmDialog must close when can_redeem turns false')

  // Non-array credits payload does not throw
  h.setQuery(['codex-lb', 'credits'], {
    data: { can_redeem: true, credits: { malformed: true } },
    isLoading: false,
    isError: false
  })
  tree = renderPage()
  assert.match(textContent(findSectionByTitle(tree, 'Banked reset credits')), /None available\./)
})

test('CodexLbChip marks cached capacity as stale on error, recovers cleanly, and uses worst-of dual-window tone', async () => {
  const h = createHarness()
  const { renderChip } = await h.loadPlugin()

  // Initial status.isError (no status.data yet) renders error chip with aria-label
  h.setQuery(['codex-lb', 'status'], { data: undefined, isLoading: false, isError: true, error: new Error('gateway down') })
  h.setQuery(['codex-lb', 'usage'], { data: undefined, isLoading: false, isError: false })
  let chip = renderChip()
  assert.ok(chip, 'initial status error should render chip')
  let dot = findAll(chip, n => n.type === StatusDot)[0]
  let btn = findAll(chip, n => n.type === 'button')[0]
  assert.equal(dot.props.tone, 'bad')
  assert.match(textContent(btn), /error/i)
  assert.match(btn.props['aria-label'], /gateway down/)

  // Cached primary: 90 with usage.isError: true MUST NOT show tone 'good' and MUST include stale marker
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_only', tiers: {} }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: 90, secondary: 80 } },
    isLoading: false,
    isError: true,
    error: new Error('upstream timeout')
  })
  chip = renderChip()
  dot = findAll(chip, n => n.type === StatusDot)[0]
  btn = findAll(chip, n => n.type === 'button')[0]
  assert.notEqual(dot.props.tone, 'good')
  assert.equal(dot.props.tone, 'warn')
  assert.match(textContent(btn), /stale/i)
  assert.match(chip.props.label, /stale/i)
  assert.match(chip.props.label, /upstream timeout/)
  assert.match(btn.props['aria-label'], /stale/i)

  // Recovery when usage.isError returns to false
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: 90, secondary: 80 } },
    isLoading: false,
    isError: false
  })
  chip = renderChip()
  dot = findAll(chip, n => n.type === StatusDot)[0]
  btn = findAll(chip, n => n.type === 'button')[0]
  assert.equal(dot.props.tone, 'good')
  assert.equal(textContent(btn), '5h 90% · wk 80%')
  assert.doesNotMatch(textContent(btn), /stale|error/i)

  // Cached usage + status.isError: true marks chip as bad/stale
  h.setQuery(['codex-lb', 'status'], {
    data: { configured: true, mode: 'read_only', tiers: {} },
    isLoading: false,
    isError: true,
    error: new Error('status poll failed')
  })
  chip = renderChip()
  dot = findAll(chip, n => n.type === StatusDot)[0]
  btn = findAll(chip, n => n.type === 'button')[0]
  assert.equal(dot.props.tone, 'bad')
  assert.match(textContent(btn), /stale/i)

  // Dual-window worst-of tone: primary 85, secondary 0 -> 'bad' (not 'good')
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_only', tiers: {} }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: 85, secondary: 0 } },
    isLoading: false,
    isError: false
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'bad')
  assert.equal(textContent(findAll(chip, n => n.type === 'button')[0]), '5h 85% · wk 0%')

  // Weekly-only (primary null, secondary 45) -> 'good' and wk-only label; secondary 5 -> 'bad'
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: null, secondary: 45 } },
    isLoading: false,
    isError: false
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'good')
  assert.equal(textContent(findAll(chip, n => n.type === 'button')[0]), 'wk 45%')

  // Weekly-only with usage.isError marks cached weekly capacity as stale
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: null, secondary: 45 } },
    isLoading: false,
    isError: true,
    error: new Error('weekly poll failed')
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'warn')
  assert.equal(textContent(findAll(chip, n => n.type === 'button')[0]), 'wk 45% · stale')

  // Non-finite primary (NaN) with finite secondary uses weekly-only display, never 5h –
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: NaN, secondary: 45 } },
    isLoading: false,
    isError: false
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'good')
  assert.equal(textContent(findAll(chip, n => n.type === 'button')[0]), 'wk 45%')

  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: null, secondary: 5 } },
    isLoading: false,
    isError: false
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'bad')
  assert.equal(textContent(findAll(chip, n => n.type === 'button')[0]), 'wk 5%')

  // Dual-window warn (85, 20) -> 'warn'; NaN/undefined -> 'muted'; cached bad + error stays 'bad'
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: 85, secondary: 20 } },
    isLoading: false,
    isError: false
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'warn')

  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: NaN, secondary: undefined } },
    isLoading: false,
    isError: false
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'muted')

  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: 5, secondary: 80 } },
    isLoading: false,
    isError: true,
    error: new Error('poll failed')
  })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'bad')
  assert.match(textContent(findAll(chip, n => n.type === 'button')[0]), /stale/i)

  // Loading with no cached usage -> 'muted'
  h.setQuery(['codex-lb', 'usage'], { data: undefined, isLoading: true, isError: false })
  chip = renderChip()
  assert.equal(findAll(chip, n => n.type === StatusDot)[0].props.tone, 'muted')
  assert.match(chip.props.label, /loading/i)
})

test('CodexLbPage surfaces status/usage/credits errors with role="alert" and loading indicators', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()

  // Initial status error (no cached status.data): shows role="alert" wrapping backend-unavailable EmptyState + Refresh button (NOT unconfigured copy)
  h.setQuery(['codex-lb', 'status'], { data: undefined, isLoading: false, isError: true, error: new Error('backend unreachable') })
  h.setQuery(['codex-lb', 'usage'], { data: undefined, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'credits'], { data: undefined, isLoading: false, isError: false })
  let tree = renderPage()
  let alerts = findAll(tree, n => n.props?.role === 'alert')
  assert.equal(alerts.length, 1)
  const unavailable = findAll(alerts[0], n => n.type === EmptyState)
  assert.equal(unavailable.length, 1)
  assert.equal(unavailable[0].props.title, 'codex-lb plugin backend unavailable')
  assert.match(unavailable[0].props.description, /backend unreachable/)
  assertHeaderBadge(tree, 'unavailable')
  assert.ok(findAll(tree, n => n.type === Button && textContent(n) === 'Refresh').length === 1)

  // Cached status.data + status.isError + usage.isError + credits.isError -> all three render role="alert"
  h.setQuery(['codex-lb', 'status'], {
    data: { configured: true, mode: 'read_only', tiers: null },
    isLoading: false,
    isError: true,
    error: new Error('status stale')
  })
  h.setQuery(['codex-lb', 'usage'], {
    data: { pool_remaining_percent: { primary: 60, secondary: 70 } },
    isLoading: false,
    isError: true,
    error: new Error('usage stale')
  })
  h.setQuery(['codex-lb', 'credits'], {
    data: { credits: [{ account: 'al…@example.test' }], can_redeem: true },
    isLoading: false,
    isError: true,
    error: new Error('credits failed')
  })
  tree = renderPage()
  alerts = findAll(tree, n => n.props?.role === 'alert')
  assert.equal(alerts.length, 3)
  assertHeaderBadge(tree, 'read-only · stale')
  assert.match(textContent(alerts[0]), /status stale/)
  assert.match(textContent(alerts[1]), /usage stale/)
  assert.match(textContent(alerts[2]), /credits failed/)
  const [creditBadge] = findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Badge)
  assert.equal(textContent(creditBadge), 'read-only')

  // PoolSection and TotalsSection show loading indicator while usage.isLoading is true
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_only', tiers: null }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], { data: undefined, isLoading: true, isError: false })
  h.setQuery(['codex-lb', 'credits'], { data: { credits: [], can_redeem: false }, isLoading: false, isError: false })
  tree = renderPage()
  assert.match(textContent(findSectionByTitle(tree, 'Pool remaining')), /Loading…/)
  assert.match(textContent(findSectionByTitle(tree, 'Totals (this API key)')), /Loading…/)
})

test('CreditsSection disables redemption when /status is read_only even with cached credits can_redeem true', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  const futureIso = new Date(Date.now() + 3600_000).toISOString()
  const credit = { account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: futureIso }

  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 50, secondary: 50 } }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [credit] }, isLoading: false, isError: false })

  let tree = renderPage()
  assertHeaderBadge(tree, 'read/write')
  const redeemBtn = findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)[0]
  assert.ok(redeemBtn)
  redeemBtn.props.onClick()
  tree = renderPage()
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true)

  // /status flips to read_only while /reset-credits still serves cached can_redeem: true
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_only', tiers: null }, isLoading: false, isError: false })
  tree = renderPage()
  assertHeaderBadge(tree, 'read-only')
  const section = findSectionByTitle(tree, 'Banked reset credits')
  assert.equal(findAll(section, n => n.type === Button).length, 0, 'read_only status must hide Redeem buttons despite stale credits.can_redeem')
  const [tip] = findAll(section, n => n.type === Tip)
  assert.equal(tip.props.label, 'Set mode: read_write in plugin settings to redeem')
  assert.equal(tip.props.children.type, Badge)
  assert.equal(textContent(tip.props.children), 'read-only')

  const dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
  assert.equal(dialog.props.open, false, 'dialog must close when /status becomes read_only')
  await dialog.props.onConfirm()
  assert.equal(h.restCalls.length, 0, 'onConfirm must not POST when /status is read_only')
})

test('CreditsSection rejects expired or removed credits from open dialog and treats Unix timestamp 0 as expired', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  const originalNow = Date.now
  let fakeNow = 1_800_000_000_000
  Date.now = () => fakeNow

  try {
    const validCredit = { account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: fakeNow + 60_000 }
    const zeroNumCredit = { account_id: 'acc-0n', redeem_id: 'red-0n', account: 'ze…@example.test', expires_at: 0 }
    const zeroStrCredit = { account_id: 'acc-0s', redeem_id: 'red-0s', account: 'zs…@example.test', expires_at: '0' }

    h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
    h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 50, secondary: 50 } }, isLoading: false, isError: false })
    h.setQuery(['codex-lb', 'credits'], {
      data: { can_redeem: true, credits: [validCredit, zeroNumCredit, zeroStrCredit] },
      isLoading: false,
      isError: false
    })

    let tree = renderPage()
    let section = findSectionByTitle(tree, 'Banked reset credits')
    const listContainer = findAll(section, n => n.key === 'credits-list')[0]
    const zeroNumText = textContent(listContainer.props.children[1])
    const zeroStrText = textContent(listContainer.props.children[2])
    assert.match(zeroNumText, /expired /i, 'numeric Unix timestamp 0 must format as expired')
    assert.doesNotMatch(zeroNumText, /expiry unknown/i)
    assert.match(zeroStrText, /expired /i, 'string Unix timestamp "0" must format as expired')
    assert.doesNotMatch(zeroStrText, /expiry unknown/i)

    const buttons = findAll(section, n => n.type === Button)
    assert.equal(buttons[0].props.disabled, false)
    assert.equal(buttons[1].props.disabled, true, 'numeric 0 expiry must disable Redeem')
    assert.equal(buttons[2].props.disabled, true, 'string "0" expiry must disable Redeem')

    // Case 1: credit expires while dialog is open without re-rendering before Confirm is clicked
    buttons[0].props.onClick()
    tree = renderPage()
    let dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, true)

    fakeNow += 120_000
    await dialog.props.onConfirm()
    assert.equal(h.restCalls.length, 0, 'onConfirm must refuse POST once credit has expired')
    tree = renderPage()
    assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, false)

    // Case 2: credit expires between renders -> dialog closes and pending is cleared
    const laterCredit = { account_id: 'acc-2', redeem_id: 'red-2', account: 'bo…@example.test', expires_at: fakeNow + 60_000 }
    h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [laterCredit] }, isLoading: false, isError: false })
    tree = renderPage()
    findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)[0].props.onClick()
    tree = renderPage()
    assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true)

    fakeNow += 120_000
    tree = renderPage()
    dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, false, 'dialog must close when pending credit expires on re-render')
    await dialog.props.onConfirm()
    assert.equal(h.restCalls.length, 0)

    // Case 3: credit disappears from list while dialog is open -> dialog closes, refuses POST, and does not reopen if re-added
    const removableCredit = { account_id: 'acc-3', redeem_id: 'red-3', account: 'ca…@example.test', expires_at: fakeNow + 60_000 }
    h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [removableCredit] }, isLoading: false, isError: false })
    tree = renderPage()
    findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)[0].props.onClick()
    tree = renderPage()
    assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true)

    h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [] }, isLoading: false, isError: false })
    tree = renderPage()
    dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, false, 'dialog must close when pending credit is removed from list')
    await dialog.props.onConfirm()
    assert.equal(h.restCalls.length, 0, 'onConfirm must refuse POST when credit is no longer in list')

    h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [removableCredit] }, isLoading: false, isError: false })
    tree = renderPage()
    assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, false, 'cleared pending dialog must not reopen if credit returns')
  } finally {
    Date.now = originalNow
  }
})

test('CreditsSection clears pending on permission revocation so restoring permission never reopens old dialog', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  const futureIso = new Date(Date.now() + 3600_000).toISOString()
  const credit = { account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: futureIso }

  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 50, secondary: 50 } }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [credit] }, isLoading: false, isError: false })

  // Toggle credits.can_redeem: true -> false -> true
  let tree = renderPage()
  findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)[0].props.onClick()
  tree = renderPage()
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true)

  h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: false, credits: [credit] }, isLoading: false, isError: false })
  tree = renderPage()
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, false)

  h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [credit] }, isLoading: false, isError: false })
  tree = renderPage()
  assert.equal(
    findAll(tree, n => n.type === ConfirmDialog)[0].props.open,
    false,
    'toggling credits.can_redeem false -> true must not reopen an old confirmation dialog'
  )

  // Toggle /status mode: read_write -> read_only -> read_write
  findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)[0].props.onClick()
  tree = renderPage()
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true)

  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_only', tiers: null }, isLoading: false, isError: false })
  tree = renderPage()
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, false)

  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
  tree = renderPage()
  assert.equal(
    findAll(tree, n => n.type === ConfirmDialog)[0].props.open,
    false,
    'toggling /status read_only -> read_write must not reopen an old confirmation dialog'
  )
})

test('CodexLbChip surfaces status.isError even when cached status.data has configured: false', async () => {
  const h = createHarness()
  const { renderChip } = await h.loadPlugin()

  // Unconfigured without error stays hidden (null)
  h.setQuery(['codex-lb', 'status'], {
    data: { configured: false, mode: 'read_only', tiers: null },
    isLoading: false,
    isError: false
  })
  h.setQuery(['codex-lb', 'usage'], { data: undefined, isLoading: false, isError: false })
  assert.equal(renderChip(), null)

  // Cached configured: false + status.isError: true MUST render error chip instead of null
  h.setQuery(['codex-lb', 'status'], {
    data: { configured: false, mode: 'read_only', tiers: null },
    isLoading: false,
    isError: true,
    error: new Error('status refresh timed out')
  })
  const chip = renderChip()
  assert.ok(chip, 'error chip must render when status.isError is true even if cached configured is false')
  const dot = findAll(chip, n => n.type === StatusDot)[0]
  const btn = findAll(chip, n => n.type === 'button')[0]
  assert.equal(dot.props.tone, 'bad')
  assert.match(textContent(btn), /error/i)
  assert.match(chip.props.label, /status refresh timed out/)
  assert.match(btn.props['aria-label'], /status refresh timed out/)
  btn.props.onClick()
  assert.equal(h.navigations.at(-1), '/codex-lb')
})

test('CreditsSection ignores stale onClose callbacks when a newer credit dialog is open or in flight', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  const originalNow = Date.now
  let fakeNow = 1_800_000_000_000
  Date.now = () => fakeNow

  try {
    const creditA = { account_id: 'acc-a', redeem_id: 'red-a', account: 'al…@example.test', expires_at: fakeNow + 60_000 }
    const creditB = { account_id: 'acc-b', redeem_id: 'red-b', account: 'bo…@example.test', expires_at: fakeNow + 600_000 }

    h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
    h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 50, secondary: 50 } }, isLoading: false, isError: false })
    h.setQuery(['codex-lb', 'credits'], {
      data: { can_redeem: true, credits: [creditA, creditB] },
      isLoading: false,
      isError: false
    })

    // Open credit A and capture its onClose closure before it expires
    let tree = renderPage()
    let buttons = findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)
    assert.equal(buttons.length, 2)
    buttons[0].props.onClick()
    tree = renderPage()
    let dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, true)
    assert.match(dialog.props.description, /al…@example\.test/)
    const staleOnCloseA = dialog.props.onClose

    // Credit A expires; onConfirm refuses POST and clears pending (ConfirmDialog then schedules a delayed onClose)
    fakeNow += 120_000
    await dialog.props.onConfirm()
    assert.equal(h.restCalls.length, 0, 'expired credit A must not POST')
    tree = renderPage()
    assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, false)

    // Case 1: User opens valid credit B (idle); A's delayed onClose fires and must NOT dismiss B
    buttons = findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)
    assert.equal(buttons[0].props.disabled, true, 'expired credit A must be disabled')
    assert.equal(buttons[1].props.disabled, false, 'valid credit B must remain enabled')
    buttons[1].props.onClick()
    tree = renderPage()
    dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, true)
    assert.match(dialog.props.description, /bo…@example\.test/)
    const staleOnCloseB = dialog.props.onClose

    staleOnCloseA()
    tree = renderPage()
    dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, true, 'delayed onClose from credit A must not dismiss idle credit B')
    assert.match(dialog.props.description, /bo…@example\.test/)

    // Case 2: User confirms credit B with an unresolved in-flight POST; stale onClose closures from A or B must NOT dismiss B
    let resolveRedeemB
    h.setRestImpl(() => new Promise(resolve => { resolveRedeemB = resolve }))
    const confirmBPromise = dialog.props.onConfirm()
    assert.equal(h.restCalls.length, 1)
    assert.deepEqual(h.restCalls[0].opts.body, { account_id: 'acc-b', redeem_id: 'red-b' })

    tree = renderPage()
    dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, true)

    staleOnCloseA()
    staleOnCloseB()
    tree = renderPage()
    dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, true, 'stale onClose closures must not dismiss in-flight credit B')
    assert.match(dialog.props.description, /bo…@example\.test/)

    // Once credit B's POST settles, B's own onClose closes the dialog cleanly
    resolveRedeemB({ account: 'bo…@example.test' })
    await confirmBPromise
    tree = renderPage()
    dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
    assert.equal(dialog.props.open, true)
    dialog.props.onClose()
    tree = renderPage()
    assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, false)
  } finally {
    Date.now = originalNow
  }
})

test('CreditsSection closes dialog and disables redemption when /status returns 404 with cached read_write data', async () => {
  const h = createHarness()
  const { renderPage } = await h.loadPlugin()
  const futureIso = new Date(Date.now() + 3600_000).toISOString()
  const credit = { account_id: 'acc-1', redeem_id: 'red-1', account: 'al…@example.test', expires_at: futureIso }

  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'usage'], { data: { pool_remaining_percent: { primary: 50, secondary: 50 } }, isLoading: false, isError: false })
  h.setQuery(['codex-lb', 'credits'], { data: { can_redeem: true, credits: [credit] }, isLoading: false, isError: false })

  let tree = renderPage()
  assert.equal(h.getQueryOpts(['codex-lb', 'credits']).enabled, true)
  const redeemBtn = findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button)[0]
  assert.ok(redeemBtn)
  redeemBtn.props.onClick()
  tree = renderPage()
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true)

  // A transient error leaves the last known mode and credit action visible.
  h.setQuery(['codex-lb', 'status'], {
    data: { configured: true, mode: 'read_write', tiers: null },
    isError: true,
    error: new Error('502: {"detail":"codex-lb answered HTTP 502 for /usage"}')
  })
  tree = renderPage()
  assertHeaderBadge(tree, 'read/write · stale')
  assert.equal(findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button).length, 1)
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, true)

  // /status fails with HTTP 404 while retaining cached configured: true, mode: 'read_write'
  const notFoundError = new Error('404: {"detail": "No such API endpoint"}')
  h.setQuery(['codex-lb', 'status'], {
    data: { configured: true, mode: 'read_write', tiers: null },
    isLoading: false,
    isError: true,
    error: notFoundError
  })
  tree = renderPage()
  assertHeaderBadge(tree, 'unavailable')
  assert.equal(h.getQueryOpts(['codex-lb', 'credits']).enabled, false, '404 status must disable credits query')

  const section = findSectionByTitle(tree, 'Banked reset credits')
  assert.equal(findAll(section, n => n.type === Button).length, 0, '404 status must disable/hide Redeem buttons despite cached read_write data')
  const [tip] = findAll(section, n => n.type === Tip)
  assert.equal(tip.props.label, 'Backend status is unavailable; redeeming is disabled')
  assert.equal(tip.props.children.type, Badge)
  assert.equal(textContent(tip.props.children), 'unavailable')

  const dialog = findAll(tree, n => n.type === ConfirmDialog)[0]
  assert.equal(dialog.props.open, false, 'dialog must close immediately when /status returns 404')
  await dialog.props.onConfirm()
  assert.equal(h.restCalls.length, 0, 'onConfirm must send zero POSTs when /status returns 404')

  // Recovering from 404 must not reopen the cleared confirmation dialog
  h.setQuery(['codex-lb', 'status'], { data: { configured: true, mode: 'read_write', tiers: null }, isLoading: false, isError: false })
  tree = renderPage()
  assert.equal(h.getQueryOpts(['codex-lb', 'credits']).enabled, true)
  assert.equal(findAll(tree, n => n.type === ConfirmDialog)[0].props.open, false, 'recovering from 404 must not reopen cleared dialog')
  assert.equal(findAll(findSectionByTitle(tree, 'Banked reset credits'), n => n.type === Button).length, 1)
})
