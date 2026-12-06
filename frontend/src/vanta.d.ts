declare module 'vanta/dist/vanta.net.min' {
  const NET: (options: Record<string, unknown>) => { destroy: () => void };
  export default NET;
}

declare module 'vanta/dist/vanta.fog.min' {
  const FOG: (options: Record<string, unknown>) => { destroy: () => void };
  export default FOG;
}
