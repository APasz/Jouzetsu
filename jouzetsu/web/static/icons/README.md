# Interface and capability icons

`sprite.svg` is shared by server-rendered controls and browser-created icons. Symbols retain their original viewBoxes and path data; SVG scales each symbol into the shared viewport.

## Phosphor interface icons

Bundled from [@phosphor-icons/core 2.1.1](https://github.com/phosphor-icons/core), commit `2b75f3ad12b420c9504ef05df8d2564a28f8500e`. See [PHOSPHOR-LICENSE.txt](PHOSPHOR-LICENSE.txt).

Only the icons used by Jouzetsu are included. Regular is the normal weight; the armed Continue gesture uses the native Bold play icon. The Jouzetsu logo remains separate.

The sprite retains the original path data unchanged. Each source SVG root is replaced by a symbol with its application name and the original 256-square viewBox. Colour is inherited through currentColor. The content digest in its URL invalidates browser caches when updated.

Source files are relative to https://github.com/phosphor-icons/core/tree/2b75f3ad12b420c9504ef05df8d2564a28f8500e/. The checksums below refer to the original downloaded SVG bytes.

| Application name | Upstream source | SHA-256 |
|---|---|---|
| activity | assets/regular/pulse.svg | `9c1cc6fc4b2cd292b798294f8759c9e146b41cc5606357532fe200dd07b1323b` |
| arrow-right | assets/regular/arrow-right.svg | `e45bc4a12592b8723110db42c6deffdf177e4fe7704cf50324963fa0a59b2d74` |
| box | assets/regular/archive.svg | `bde81c0c44e80a7b8bf97f29ec11488c1b48998f2f74b2eb29e13ef8c1975e75` |
| review | assets/regular/magnifying-glass.svg | `f9fa2561978a9a3291e8ae0ebfcb651104f5069fade8f84871627bca68889cde` |
| close | assets/regular/x.svg | `7397b15e1fa66eaf6ff9b59fe91d483cb5c3bcf75b2fe052097ab6f0593b513a` |
| download | assets/regular/download-simple.svg | `c48678aa09b44ba4974954690ee6cc846379c448a7214f8c802604c2a1562014` |
| fork | assets/regular/git-fork.svg | `3d4dbd24d31577e694db47938c9f4831fd0db1442b97fe493503086681c01ff4` |
| image | assets/regular/image.svg | `642a0575f7b5a7ea2f5fefa6f27a5dc57683911845b85213a7e33652c2a3179d` |
| menu | assets/regular/list.svg | `fb1851842c74b40a3f42ce3d6ae0e67ede556b624218e79c0f4ead7d9ceec51f` |
| lock | assets/regular/lock.svg | `7f9e0acc09a417a48328cd5b74e95de98989c5af1710ca5da705179da75c72d9` |
| lightbulb | assets/regular/lightbulb.svg | `b61e4d9685a1d74e579a7dbbe0d5222bdf8dcdcaf5b67825a17ff45363e4fadd` |
| merge | assets/regular/arrows-merge.svg | `539b016c43d95d693548f3a50d41b31e5602209df9881d688092ee85cc6624ab` |
| more | assets/regular/dots-three.svg | `ca4e748007101155641ec3041cd129bb03a8030d0eed16e313b9dd75e6beac77` |
| minus | assets/regular/minus.svg | `5a068d1cfd707fde5ddb0ce0623958123b6a5afba98401318983aeb0fdad6382` |
| warning | assets/regular/warning-circle.svg | `e48a90760a68659fd3f06dd9187e471aead4877c72e915339071b2c7f7bd714c` |
| pencil | assets/regular/pencil-simple.svg | `999530da442f44d8cf0054364373d16150f3e082c2ac294a4988a9c3a4295c28` |
| play | assets/regular/play.svg | `885b3ed2095889c4ff063dac35dc424cb9f6c00273ab44e2f90dc9dadbee661a` |
| play-bold | assets/bold/play-bold.svg | `f54e774d80d2b4d134a4babd3c03ee2a217aa4856566ed0a288e48e1a2f29d16` |
| plus | assets/regular/plus.svg | `d688feb9dd2e41c1721d6906a05a2a42e18cd774762fe706d72b2bdfd91cddc4` |
| refresh | assets/regular/arrows-clockwise.svg | `2e80fbc9c5c37553934c9ebbd6324bf7fabe9a4b4d7c2445d99edfce55cc22df` |
| save | assets/regular/floppy-disk.svg | `067b385ee62469be500d2d5bcd10e2aedd7529cd615ed180fa8414aaef0e40ab` |
| scissors | assets/regular/scissors.svg | `54180ec6ac157bafe78c40b16a0a03b588886e1e86497241c97ba9f4aacdeab8` |
| send | assets/regular/paper-plane-tilt.svg | `0dbff2ada31c963dfd95bfe2ab2cb39a90fe7100eb7c1724577444a1d8a7c26d` |
| settings | assets/regular/gear.svg | `5c0cb3ba307c72babf78d952d9140c682ff30307fedc7fbb87c9a293c1e2fd64` |
| shield | assets/regular/shield-check.svg | `bb04d552c0baaaabd90f7eb60760cb0c7ddb7e9f47e4b76e9599ddd7dfd8eaa7` |
| stop | assets/regular/stop.svg | `90c8296c46c18d913784d0c3d6c66bbbfcf536b161a0387659d65dc2548ba623` |
| trash | assets/regular/trash.svg | `e6a830c0409f9e101e3695c981eef98427d39fd01f502b9cbd6900930b01f19c` |

## LM Studio capability icons

These are the four capability icons used by LM Studio 0.4.28+2, verified against its bundled SVG definitions. They are bundled from the original open-source projects, so LM Studio need not be installed. Only confirmed capabilities receive badges; basic and unknown capabilities have no icon or fallback text. The FIM icon is available as `render_icon("fim")`, but no FIM capability is inferred because LM Studio's public model API does not expose it.

| Application name | Upstream source | SHA-256 |
|---|---|---|
| vision | [Feather 4.29.2: eye.svg](https://github.com/feathericons/feather/blob/v4.29.2/icons/eye.svg) | `3e6c211d83ca5a71baec90ec51a97ff52ce1df17307e3c56254958bc5e54daaf` |
| tool-use | [Lucide 0.468.0: hammer.svg](https://github.com/lucide-icons/lucide/blob/0.468.0/icons/hammer.svg) | `2d0c9b5627d1a59ef769d64ce411c9467d1fbdd6f92f5d2c0bbed9d7aa825225` |
| reasoning | [Lucide 0.468.0: brain.svg](https://github.com/lucide-icons/lucide/blob/0.468.0/icons/brain.svg) | `8c07e052620014d2beb9b646f2056a1c4655ff635087c4197b63cc0df9c17440` |
| fim | [Ant Design: column-width.svg](https://github.com/ant-design/ant-design-icons/blob/7f2516ac91226d2b41f93b35cb5197c8d94f7189/packages/icons-svg/svg/outlined/column-width.svg) | `9df955c4d1a1494378f28254a82df18c40df8055a7a2162dc5a2aae4029f428d` |

Licenses: [Feather (MIT)](FEATHER-LICENSE.txt), [Lucide (ISC)](LUCIDE-LICENSE.txt), [Ant Design (MIT)](ANT-DESIGN-LICENSE.txt).
