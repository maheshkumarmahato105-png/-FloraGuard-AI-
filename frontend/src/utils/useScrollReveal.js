import { createElement, useEffect, useRef, useState } from 'react';

function prefersReducedMotion() {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/**
 * Lightweight IntersectionObserver scroll-reveal hook inspired by Apple's crisp reveal choreography.
 * Safely defaults to visible when IntersectionObserver is unavailable (SSR / JSDOM tests) or reduced motion is enabled.
 */
export function useScrollReveal({ threshold = 0.12, rootMargin = '0px 0px -36px 0px', once = true } = {}) {
  const ref = useRef(null);
  const [visible, setVisible] = useState(() => {
    if (typeof window === 'undefined' || typeof IntersectionObserver !== 'function') {
      return true;
    }
    return prefersReducedMotion();
  });

  useEffect(() => {
    if (visible && once) return undefined;
    if (typeof IntersectionObserver !== 'function' || prefersReducedMotion()) {
      setVisible(true);
      return undefined;
    }

    const node = ref.current;
    if (!node) return undefined;

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setVisible(true);
            if (once) observer.unobserve(entry.target);
          } else if (!once) {
            setVisible(false);
          }
        }
      },
      { threshold, rootMargin }
    );

    observer.observe(node);
    return () => observer.disconnect();
  }, [threshold, rootMargin, once, visible]);

  return [ref, visible];
}

export function Reveal({
  as: Component = 'div',
  delay = 0,
  className = '',
  style = {},
  children,
  ...rest
}) {
  const [ref, visible] = useScrollReveal();
  return createElement(
    Component,
    {
      ref,
      'data-reveal': visible ? 'visible' : 'hidden',
      className,
      style: {
        '--reveal-delay': `${delay}ms`,
        ...style,
      },
      ...rest,
    },
    children
  );
}

export default useScrollReveal;
