import '../discovery/discovery.css'
import './appearance-overview.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useRef } from 'react'

import { LanguageSwitcher } from '@/components/language-switcher'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { $chatTextScale, CHAT_TEXT_SCALE_PRESETS, setChatTextScale } from '@/store/chat-text-scale'
import { $composerAutopredict, setComposerAutopredict } from '@/store/composer-autopredict'
import { $edgeHoverReveal, setEdgeHoverReveal } from '@/store/edge-hover-reveal'
import { recordIaAction } from '@/store/ia-metrics'
import { $spentTipCount, $tipsEnabled, resetTips, setTipsEnabled } from '@/store/tips'
import { $toursEnabled, setToursEnabled } from '@/store/tours'
import { useTheme } from '@/themes/context'

import { ArtworkPicker } from '../discovery/make-it-yours'
import { $artworkChoice, NO_ARTWORK, setArtworkShown } from '../redesign/artwork'

import { appearanceOverviewCopy } from './appearance-overview-copy'
import { AccentRow, ColorModeRow, SidebarViewRow } from './appearance-theme-rows'
import { InterfaceModeSettings, RedesignedInterfaceToggle } from './interface-mode-settings'
import { ListRow, RowFootnoteAction, SettingsContent, ToggleRow } from './primitives'
import { SettingsCard, SettingsDisclosure, SettingsGroup, SettingsPageDescription } from './settings-card'
import { SETTING_IDS, settingElementId } from './settings-manifest'
import {
  SettingsPageSearchField,
  SettingsPageSearchResults,
  type SettingsPageSearchState
} from './settings-page-search'
import { forHost, useSettingsPagesCopy } from './settings-pages-copy'
import { useSettingDeepLink } from './use-setting-deep-link'

const ids = SETTING_IDS.appearance

interface AppearanceOverviewProps {
  advanced: ReactNode
  search: SettingsPageSearchState
}

export function AppearanceOverview({ advanced, search }: AppearanceOverviewProps) {
  const { t, locale, isSavingLocale } = useI18n()
  const copy = appearanceOverviewCopy(locale)
  const pages = useSettingsPagesCopy()
  const { defaultThemeName, setTheme, themeName } = useTheme()
  const ownsArtwork = themeName === defaultThemeName
  const chatTextScale = useStore($chatTextScale)
  const composerAutopredict = useStore($composerAutopredict)
  const edgeHoverReveal = useStore($edgeHoverReveal)
  const tipsEnabled = useStore($tipsEnabled)
  const toursEnabled = useStore($toursEnabled)
  const spentTips = useStore($spentTipCount)
  const artworkChoice = useStore($artworkChoice)
  const advancedRef = useRef<HTMLDetailsElement>(null)
  const pendingSetting = useSettingDeepLink('config:appearance')
  // A deep link to a row this page folds into Advanced must reveal the card
  // before the shared highlight scrolls to it. Ask the DOM where the row
  // actually landed instead of keeping a list of every overview row here.
  useEffect(() => {
    if (!pendingSetting || !advancedRef.current) {
      return
    }

    const target = document.getElementById(settingElementId(pendingSetting))

    if (target && advancedRef.current.contains(target)) {
      advancedRef.current.open = true
    }
  }, [pendingSetting])

  return (
    <SettingsContent>
      <SettingsPageDescription className="appearance-overview-intro">{copy.intro}</SettingsPageDescription>
      <SettingsPageSearchField
        onChange={search.setQuery}
        placeholder={t.settings.search.appearancePlaceholder}
        value={search.query}
      />
      {search.isSearching ? (
        <SettingsPageSearchResults entries={search.results} onSelect={() => search.setQuery('')} query={search.query} />
      ) : (
        <div className="appearance-overview" data-slot="appearance-overview">
          <section
            aria-label={t.settings.appearance.themeTitle}
            className="appearance-mode-section appearance-make-it-yours"
            id={settingElementId(ids.theme)}
          >
            <div className="portal-section-head global-settings-section-head">
              <h3>{t.settings.appearance.themeTitle}</h3>
              <div className="portal-section-trailing">
                <span className="portal-section-meta">{forHost(pages.savedHere)}</span>
              </div>
            </div>
            {/* Color mode, accent and sidebar view as titled rows (HADESK-644); Spacing stays in Window &
              layout and Advanced › Layout, since it also sizes every other list. */}
            <SettingsCard>
              <ColorModeRow />
              <AccentRow />
              <SidebarViewRow />
            </SettingsCard>
            <ArtworkPicker
              disabled={!ownsArtwork}
              disabledNote={copy.artworkDisabledNote}
              onResetTheme={() => setTheme(defaultThemeName)}
              resetThemeLabel={copy.switchToPortal}
            />
          </section>

          <SettingsGroup meta={forHost(pages.savedHere)} title={copy.reading}>
            <SettingsCard>
              {/* Simple | Advanced sits on the overview itself: switching modes must never require
                opening Advanced or finding Window & layout. */}
              <InterfaceModeSettings includeShellToggle={false} />
              <RedesignedInterfaceToggle />
              <ToggleRow
                checked={edgeHoverReveal}
                description={t.settings.appearance.edgeHoverRevealDesc}
                id={settingElementId(ids.edgeHoverReveal)}
                label={t.settings.appearance.edgeHoverRevealTitle}
                onChange={setEdgeHoverReveal}
              />
              <ToggleRow
                checked={composerAutopredict}
                description={t.settings.appearance.composerAutopredictDesc}
                id={settingElementId(ids.composerAutopredict)}
                label={t.settings.appearance.composerAutopredictTitle}
                onChange={setComposerAutopredict}
              />
              <ListRow
                action={
                  <SegmentedControl
                    className="appearance-text-size-control"
                    onChange={value => {
                      triggerHaptic('selection')
                      setChatTextScale(Number(value))
                    }}
                    options={CHAT_TEXT_SCALE_PRESETS.map(value => ({ id: String(value), label: `${value}%` }))}
                    value={String(chatTextScale)}
                  />
                }
                className="appearance-text-size-row"
                description={copy.sizeDescription}
                id={settingElementId(ids.chatTextScale)}
                title={copy.size}
              />
              <ListRow
                action={<LanguageSwitcher />}
                description={isSavingLocale ? t.language.saving : copy.languageDescription}
                id={settingElementId(ids.language)}
                title={t.language.label}
              />
              {/* The one tips switch (Advanced repeats neither half): it answers both settings'
                deep links and keeps the spent-tip reset. */}
              <div id={settingElementId(ids.tours)}>
                <ToggleRow
                  below={
                    spentTips > 0 && (
                      <RowFootnoteAction onClick={resetTips}>
                        {t.settings.appearance.tipsReset(spentTips)}
                      </RowFootnoteAction>
                    )
                  }
                  checked={tipsEnabled || toursEnabled}
                  description={copy.tipsDescription}
                  id={settingElementId(ids.tips)}
                  label={copy.tips}
                  onChange={enabled => {
                    setTipsEnabled(enabled)
                    setToursEnabled(enabled)
                  }}
                />
              </div>
              <ToggleRow
                below={
                  !ownsArtwork && (
                    <RowFootnoteAction onClick={() => setTheme(defaultThemeName)}>
                      {copy.switchToPortal}
                    </RowFootnoteAction>
                  )
                }
                checked={ownsArtwork && artworkChoice !== NO_ARTWORK}
                description={ownsArtwork ? copy.artworkDescription : copy.artworkDisabledNote}
                disabled={!ownsArtwork}
                id={settingElementId(ids.artwork)}
                label={copy.artwork}
                onChange={shown => {
                  if (!ownsArtwork) {
                    return
                  }

                  setArtworkShown(shown)
                  recordIaAction(shown ? 'ia.theme_pick.art_default' : 'ia.theme_pick.art_none')
                }}
              />
            </SettingsCard>
          </SettingsGroup>

          <SettingsDisclosure
            description={copy.advancedDescription}
            ref={advancedRef}
            title={t.settings.sections.advanced}
          >
            {advanced}
          </SettingsDisclosure>
        </div>
      )}
    </SettingsContent>
  )
}
