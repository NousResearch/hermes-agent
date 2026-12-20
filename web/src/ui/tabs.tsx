import type React from "react";
import { createContext, useCallback, useContext, useId, useMemo, useState } from "react";

interface TabsContextValue {
  value: string;
  setValue: (value: string) => void;
  baseId: string;
}

const TabsContext = createContext<TabsContextValue | null>(null);

function useTabsContext(component: string): TabsContextValue {
  const context = useContext(TabsContext);
  if (!context) {
    throw new Error(`${component} must be rendered inside Tabs.`);
  }
  return context;
}

function idPart(value: string): string {
  return value.replace(/[^a-zA-Z0-9_-]/g, "-");
}

export interface TabsProps extends Omit<React.HTMLAttributes<HTMLDivElement>, "onChange"> {
  value?: string;
  defaultValue?: string;
  onValueChange?: (value: string) => void;
  children: React.ReactNode;
}

export function Tabs({
  value,
  defaultValue,
  onValueChange,
  className,
  children,
  ...props
}: TabsProps): React.JSX.Element {
  const [uncontrolledValue, setUncontrolledValue] = useState(defaultValue ?? "");
  const controlled = value !== undefined;
  const selectedValue = value ?? uncontrolledValue;
  const baseId = useId().replace(/[^a-zA-Z0-9_-]/g, "");

  const setValue = useCallback(
    (nextValue: string) => {
      if (!controlled) {
        setUncontrolledValue(nextValue);
      }
      onValueChange?.(nextValue);
    },
    [controlled, onValueChange],
  );

  const contextValue = useMemo(
    () => ({ value: selectedValue, setValue, baseId }),
    [baseId, selectedValue, setValue],
  );

  return (
    <TabsContext.Provider value={contextValue}>
      <div {...props} className={className} data-orientation="horizontal">
        {children}
      </div>
    </TabsContext.Provider>
  );
}

export type TabsListProps = React.HTMLAttributes<HTMLDivElement>;

export function TabsList({ className, children, ...props }: TabsListProps): React.JSX.Element {
  useTabsContext("TabsList");

  return (
    <div
      {...props}
      aria-orientation="horizontal"
      className={[
        "flex flex-wrap items-center gap-1 rounded-lg border border-line-subtle bg-inset p-1",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      role="tablist"
    >
      {children}
    </div>
  );
}

export interface TabsTriggerProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  value: string;
}

export function TabsTrigger({
  value,
  disabled = false,
  className,
  children,
  onClick,
  onKeyDown,
  type = "button",
  ...props
}: TabsTriggerProps): React.JSX.Element {
  const { value: selectedValue, setValue, baseId } = useTabsContext("TabsTrigger");
  const selected = selectedValue === value;
  const triggerId = `${baseId}-tab-${idPart(value)}`;
  const panelId = `${baseId}-panel-${idPart(value)}`;

  const handleClick = (event: React.MouseEvent<HTMLButtonElement>): void => {
    onClick?.(event);
    if (!event.defaultPrevented && !disabled) {
      setValue(value);
    }
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>): void => {
    onKeyDown?.(event);
    if (event.defaultPrevented || disabled) {
      return;
    }

    const key = event.key;
    if (
      key !== "ArrowLeft" &&
      key !== "ArrowRight" &&
      key !== "ArrowUp" &&
      key !== "ArrowDown" &&
      key !== "Home" &&
      key !== "End"
    ) {
      return;
    }

    const tablist = event.currentTarget.closest('[role="tablist"]');
    if (!tablist) {
      return;
    }
    const tabs = Array.from(
      tablist.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'),
    );
    if (tabs.length === 0) {
      return;
    }

    const currentIndex = tabs.indexOf(event.currentTarget);
    const lastIndex = tabs.length - 1;
    let nextIndex = currentIndex;

    if (key === "Home") {
      nextIndex = 0;
    } else if (key === "End") {
      nextIndex = lastIndex;
    } else if (key === "ArrowLeft" || key === "ArrowUp") {
      nextIndex = currentIndex <= 0 ? lastIndex : currentIndex - 1;
    } else {
      nextIndex = currentIndex >= lastIndex ? 0 : currentIndex + 1;
    }

    const nextTab = tabs[nextIndex];
    if (!nextTab) {
      return;
    }

    event.preventDefault();
    const nextValue = nextTab.dataset.value;
    if (nextValue !== undefined) {
      setValue(nextValue);
    }
    nextTab.focus();
  };

  return (
    <button
      {...props}
      aria-controls={panelId}
      aria-selected={selected}
      className={[
        "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-md border px-2.5 py-1.5 text-[11px] font-medium transition-colors disabled:pointer-events-none disabled:opacity-50",
        selected
          ? "border-accent bg-accent-tint text-content"
          : "border-transparent text-content-muted hover:border-line-subtle hover:bg-surface hover:text-content",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      data-state={selected ? "active" : "inactive"}
      data-value={value}
      disabled={disabled}
      id={triggerId}
      onClick={handleClick}
      onKeyDown={handleKeyDown}
      role="tab"
      tabIndex={selected && !disabled ? 0 : -1}
      type={type}
    >
      {children}
    </button>
  );
}

export interface TabsContentProps extends React.HTMLAttributes<HTMLDivElement> {
  value: string;
  forceMount?: boolean;
}

export function TabsContent({
  value,
  forceMount = false,
  className,
  children,
  ...props
}: TabsContentProps): React.JSX.Element {
  const { value: selectedValue, baseId } = useTabsContext("TabsContent");
  const selected = selectedValue === value;
  const triggerId = `${baseId}-tab-${idPart(value)}`;
  const panelId = `${baseId}-panel-${idPart(value)}`;

  return (
    <div
      {...props}
      aria-labelledby={triggerId}
      className={className}
      data-state={selected ? "active" : "inactive"}
      hidden={!selected}
      id={panelId}
      role="tabpanel"
      tabIndex={selected ? 0 : -1}
    >
      {selected || forceMount ? children : null}
    </div>
  );
}
