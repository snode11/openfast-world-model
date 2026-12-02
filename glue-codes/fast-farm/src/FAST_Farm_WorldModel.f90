! SPDX-License-Identifier: Apache-2.0
module FAST_Farm_WorldModel
   use iso_fortran_env, only: real64
   implicit none
   private
   integer, parameter, public :: wp = real64
   public :: ModalModel, ModeState, initialize_state, input_features, advance, basis, observe
   public :: add_basis_adjoint, reverse_step

   type ModalModel
      real(wp) :: dt, hmin, hmax
      integer :: nm, nu, ny, nf, nb
      character(48), allocatable :: input_name(:), output_name(:)
      real(wp), allocatable :: center(:), scale(:), output_scale(:)
      real(wp), allocatable :: frequency(:), damping(:), participation(:)
      real(wp), allocatable :: w(:,:), wd(:,:), wh(:,:)
   end type

   ! Velocity is scaled by the healthy angular frequency. Each column of the
   ! forcing basis drives its own coordinates in the same damped mode.
   type ModeState
      real(wp), allocatable :: q(:,:), v(:,:)
   end type
contains
   subroutine initialize_state(m, x)
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(out) :: x
      allocate(x%q(m%nf,m%nm), x%v(m%nf,m%nm))
      x%q = 0
      x%v = 0
   end subroutine

   subroutine input_features(m, u, du, f, df)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: u(:), du(:)
      real(wp), intent(out) :: f(:), df(:)
      integer :: i, j
      f(1) = 1
      df(1) = 0
      do i=1,m%nu
         j = 1+m%nu+i
         f(1+i) = (u(i)-m%center(i))/m%scale(i)
         df(1+i) = du(i)/m%scale(i)
         f(j) = tanh(f(1+i))
         df(j) = (1-f(j)**2)*df(1+i)
      end do
   end subroutine

   ! Implicit midpoint for q'' + 2*zeta*omega*g*q' + omega**2*g*q = omega**2*f.
   ! g is the positive sectional-stiffness multiplier seen by this mode.
   ! dx propagates the directional derivative of this same discrete transition.
   subroutine advance(m, h, dh, fmid, dfmid, x, dx)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: h, dh, fmid(:), dfmid(:)
      type(ModeState), intent(inout) :: x, dx
      real(wp) :: a, g, dg, den, dden, vm(m%nf), dvm(m%nf)
      integer :: k
      do k=1,m%nm
         a = acos(-1._wp)*m%frequency(k)*m%dt
         g = 1 + m%participation(k)*h
         dg = m%participation(k)*dh
         den = 1 + g*(2*a*m%damping(k)+a*a)
         dden = dg*(2*a*m%damping(k)+a*a)
         vm = (x%v(:,k) + a*(fmid-g*x%q(:,k)))/den
         dvm = (dx%v(:,k) + a*(dfmid-g*dx%q(:,k)-dg*x%q(:,k))-dden*vm)/den
         x%q(:,k) = x%q(:,k)+2*a*vm
         x%v(:,k) = 2*vm-x%v(:,k)
         dx%q(:,k) = dx%q(:,k)+2*a*dvm
         dx%v(:,k) = 2*dvm-dx%v(:,k)
      end do
   end subroutine

   subroutine basis(m, x, f, phi)
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(in) :: x
      real(wp), intent(in) :: f(:)
      real(wp), intent(out) :: phi(:)
      integer :: i, k
      phi(1:m%nf) = f
      i = m%nf
      do k=1,m%nm
         phi(i+1:i+m%nf) = x%q(:,k)
         phi(i+m%nf+1:i+2*m%nf) = x%v(:,k)
         i = i+2*m%nf
      end do
   end subroutine

   ! Independent elastic and constitutive output maps are identified from paired
   ! material perturbations. The healthy branch is integrated on the same inputs.
   subroutine observe(m, h, dh, base, dbase, phi, dphi, y, dy)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: h, dh, base(:), dbase(:), phi(:), dphi(:)
      real(wp), intent(out) :: y(:), dy(:)
      real(wp) :: material(m%ny)
      material = matmul(m%wh, phi)
      y = matmul(m%w, base) + matmul(m%wd, phi-base) + h*material
      dy = matmul(m%w, dbase) + matmul(m%wd, dphi-dbase) + h*matmul(m%wh, dphi) + dh*material
   end subroutine
   subroutine add_basis_adjoint(m,b,lambda,fbar)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: b(:)
      type(ModeState), intent(inout) :: lambda
      real(wp), intent(inout) :: fbar(:)
      integer :: k,i
      fbar=fbar+b(:m%nf)
      i=m%nf
      do k=1,m%nm
         lambda%q(:,k)=lambda%q(:,k)+b(i+1:i+m%nf)
         lambda%v(:,k)=lambda%v(:,k)+b(i+m%nf+1:i+2*m%nf)
         i=i+2*m%nf
      end do
   end subroutine

   ! Transpose of the midpoint transition with fixed h, including its forcing term.
   subroutine reverse_step(m,h,lambda,fbar)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: h
      type(ModeState), intent(inout) :: lambda
      real(wp), intent(inout) :: fbar(:)
      real(wp) :: a,g,den,adjmid(m%nf)
      integer :: k
      do k=1,m%nm
         a=acos(-1._wp)*m%frequency(k)*m%dt
         g=1+m%participation(k)*h
         den=1+g*(2*a*m%damping(k)+a*a)
         adjmid=(2*a*lambda%q(:,k)+2*lambda%v(:,k))/den
         lambda%q(:,k)=lambda%q(:,k)-a*g*adjmid
         lambda%v(:,k)=adjmid-lambda%v(:,k)
         fbar=fbar+a*adjmid
      end do
   end subroutine
end module
