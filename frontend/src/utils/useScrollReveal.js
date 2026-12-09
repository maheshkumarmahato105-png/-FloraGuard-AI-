import { createElement, useEffect, useRef, useState } from 'react';

function prefersReducedMotion() {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

// Shared singleton observer pool keyed by threshold+rootMargin so mobile doesn't spawn 15 observers
const observerPool = new Map();
const callbackMap = new WeakMap();

function getSharedObserver(threshold, rootMargin) {
  const key = `${threshold}|${rootMargin}`;
  if (observerPool.has(key)) {
    return observerPool.get(key);
  }
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          const cb = callbackMap.get(entry.target);
          if (cb) cb();
          observer.unobserve(entry.target);
          callbackMap.delete(entry.target);
        }
      }
    },
    { threshold, rootMargin }
  );
  observerPool.set(key, observer);
  return observer;
}

/**
 * Lightweight shared IntersectionObserver scroll-reveal hook for smooth 60fps mobile/desktop choreography.
 * Safely defaults to visible when IntersectionObserver is unavailable (SSR / JSDOM) or reduced motion is active.
 */
export function useScrollReveal({ threshold = 0.08, rootMargin = '0px 0px -24px 0px' } = {}) {
  const ref = useRef(null);
  const [visible, setVisible] = useState(() => {
    if (typeof window === 'undefined' || typeof IntersectionObserver !== 'function') {
      return true;
    }
    return prefersReducedMotion();
  });

  useEffect(() => {
    if (visible) return undefined;
    if (typeof IntersectionObserver !== 'function' || prefersReducedMotion()) {
      setVisible(true);
      return undefined;
    }

    const node = ref.current;
    if (!node) return undefined;

    const observer = getSharedObserver(threshold, rootMargin);
    callbackMap.set(node, () => setVisible(true));
    observer.observe(node);

    return () => {
      observer.unobserve(node);
      callbackMap.delete(node);
    };
  }, [threshold, rootMargin, visible]);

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
