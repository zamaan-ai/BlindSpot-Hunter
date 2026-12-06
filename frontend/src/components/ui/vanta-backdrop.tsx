import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

export type VantaVariant = 'net' | 'fog';

interface VantaBackdropProps {
  variant?: VantaVariant;
  className?: string;
}

/**
 * Interactive WebGL hero backdrop powered by Vanta.js + Three.js with clean StrictMode teardown
 * and automatic reduced-motion / WebGL fallback.
 */
export function VantaBackdrop({ variant = 'net', className = '' }: VantaBackdropProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [webglActive, setWebglActive] = useState(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced) {
      setWebglActive(false);
      return;
    }

    let cancelled = false;
    let effect: { destroy: () => void } | null = null;

    const init = async () => {
      try {
        (window as unknown as { THREE?: typeof THREE }).THREE = THREE;

        if (variant === 'fog') {
          const mod = await import('vanta/dist/vanta.fog.min');
          const FOG = mod.default;
          if (cancelled || !el) return;
          effect = FOG({
            el,
            THREE,
            mouseControls: true,
            touchControls: true,
            gyroControls: false,
            minHeight: 200.0,
            minWidth: 200.0,
            highlightColor: 0xf59e45,
            midtoneColor: 0xe8522d,
            lowlightColor: 0x31108f,
            baseColor: 0x020617,
            blurFactor: 0.62,
            speed: 1.35,
            zoom: 1.05,
          });
        } else {
          const mod = await import('vanta/dist/vanta.net.min');
          const NET = mod.default;
          if (cancelled || !el) return;
          effect = NET({
            el,
            THREE,
            mouseControls: true,
            touchControls: true,
            gyroControls: false,
            minHeight: 200.0,
            minWidth: 200.0,
            scale: 1.0,
            scaleMobile: 1.0,
            color: 0xf59e45,
            backgroundColor: 0x020617,
            points: 11.0,
            maxDistance: 21.0,
            spacing: 16.5,
            showDots: true,
          });
        }

        if (!cancelled) {
          setWebglActive(true);
        }
      } catch {
        if (!cancelled) {
          setWebglActive(false);
        }
      }
    };

    void init();

    return () => {
      cancelled = true;
      if (effect) {
        try {
          effect.destroy();
        } catch {
          // Ignore disposal race if WebGL context already lost
        }
      }
    };
  }, [variant]);

  return (
    <div
      className={`pointer-events-none absolute inset-0 z-0 overflow-hidden bg-slate-950 ${className}`}
      aria-hidden="true"
    >
      {/* Fallback radial lighting behind or when reduced-motion disables WebGL */}
      <div
        className={`absolute inset-0 transition-opacity duration-700 ${
          webglActive ? 'opacity-40' : 'opacity-100'
        }`}
        style={{
          background:
            'radial-gradient(circle at 75% 28%, rgba(232, 82, 45, 0.22), transparent 48%), radial-gradient(circle at 22% 72%, rgba(69, 20, 193, 0.28), transparent 52%), #020617',
        }}
      />

      <div ref={containerRef} className="absolute inset-0 h-full w-full" />

      {/* Readability scrim so hero typography stays crisp above WebGL geometry */}
      <div className="absolute inset-0 bg-gradient-to-r from-slate-950/88 via-slate-950/58 to-slate-950/28" />
      <div className="absolute inset-0 bg-gradient-to-b from-slate-950/45 via-transparent to-slate-950" />
    </div>
  );
}
