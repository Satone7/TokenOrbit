import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { translations, type Locale } from "./messages";

const STORAGE_KEY = "tokenorbit.locale";

function initialLocale(): Locale {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "en" || saved === "zh") return saved;
  } catch {
    /* Browsers may disable persistent storage. */
  }
  return navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en";
}

const LanguageContext = createContext<{ locale: Locale; change: (locale: Locale) => void } | null>(
  null
);

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [locale, change] = useState(initialLocale);
  useEffect(() => {
    document.documentElement.lang = locale === "zh" ? "zh-CN" : "en";
    document.title = `TokenOrbit · ${translations[locale].title}`;
    try {
      localStorage.setItem(STORAGE_KEY, locale);
    } catch {
      /* Keep the selection in memory. */
    }
  }, [locale]);
  return <LanguageContext.Provider value={{ locale, change }}>{children}</LanguageContext.Provider>;
}

export function useI18n() {
  const value = useContext(LanguageContext);
  if (!value) throw new Error("LanguageProvider missing");
  return { ...value, t: translations[value.locale] };
}

export function LanguageSwitch() {
  const { locale, change } = useI18n();
  return (
    <div className="segmented language">
      {(["zh", "en"] as const).map((lang) => (
        <button
          key={lang}
          type="button"
          lang={lang}
          title={lang === "zh" ? "简体中文" : "English"}
          aria-pressed={locale === lang}
          onClick={() => change(lang)}
        >
          {lang === "zh" ? "中文" : "EN"}
        </button>
      ))}
    </div>
  );
}
